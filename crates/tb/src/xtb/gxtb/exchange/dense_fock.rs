use super::*;
use super::kernel::dense_fock::KfockGradientProducts;
use crate::xtb::gxtb;
use crate::xtb::qvszp::MetricProductSupport;

#[path = "curvature.rs"]
mod curvature;
pub(crate) use curvature::{ElectronicExchange,NuclearExchange};
#[path = "../scf/exchange_response.rs"]
pub(crate) mod exchange_response;

/// Named scalar pieces of the g-xTB exchange boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Energy {
    pub mfx: Real,
    pub mfx_same_center: Real,
    pub mfx_offsite: Real,
    pub ofx: Real,
    pub ofx_offdiagonal_pair: Real,
    pub ofx_rotational_shell: Real,
    pub same_center_onsite_handoff: Real,
    pub combined_exchange: Real,
    pub total: Real,
    pub separate_exchange_total: Real,
}

/// AO-gamma backed dense MFX contribution for the SCF dense-Fock hook.
///
/// This is the production boundary for SI Eqs. 151-153. The table-backed
/// constructor builds the AO-expanded `gamma^MFX` matrix with SI Eq. 149; the
/// remaining exchange work is to recover the binary constructor defaults,
/// default `R0_AB` source, and onsite exchange correction.
#[derive(Debug, Clone)]
pub struct MullikenFock {
    gamma: Array2<Real>,
    gradient_parameters: Option<gxtb::exchange::mulliken::Kernel>,
}

impl MullikenFock {
    pub fn from_ao_gamma(gamma: Array2<Real>) -> Result<Self> {
        if gamma.nrows() == 0 || gamma.nrows() != gamma.ncols() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX AO gamma must be non-empty and square, got {:?}",
                gamma.dim()
            )));
        }
        Ok(Self {
            gamma,
            gradient_parameters: None,
        })
    }

    /// Build dense Mulliken Fock exchange from the recovered g-xTB shell tables.
    ///
    /// The x86_64 `add_exchange` caller materializes shell hardness and
    /// averaging-exponent arrays before constructing `new_exchange_fock`; this
    /// helper follows that path by expanding those shell parameters to AO-space
    /// through SI Eq. 149, while keeping `R0_AB` and global kernel constants
    /// explicit until the decompiled constructor defaults are fully mapped.
    pub fn from_gxtb_tables(
        structure: &Structure,
        basis: &BasisSet,
        reference_distances: ArrayView2<'_, Real>,
        parameters: gxtb::exchange::mulliken::Kernel,
    ) -> Result<Self> {
        let gamma =
            gxtb_mfx_ao_gamma_from_tables(structure, basis, reference_distances, parameters)?;
        let mut this = Self::from_ao_gamma(gamma)?;
        this.gradient_parameters = Some(parameters);
        Ok(this)
    }

    /// Build dense Mulliken Fock exchange with recovered g-xTB defaults.
    ///
    /// This is the binary-aligned default route for SI Eq. 149: shell
    /// parameters come from the recovered MFX tables, `R0_AB` comes from the
    /// x64 `add_exchange` reference-distance construction, and global kernel
    /// constants come from `new_exchange_fock` / `get_gmulliken_0d`.
    pub fn from_gxtb_tables_with_gxtb_defaults(
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Self> {
        let reference_distances = gxtb_mfx_reference_distances_from_tables(structure)?;
        Self::from_gxtb_tables(
            structure,
            basis,
            reference_distances.view(),
            gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
        )
    }

    pub fn gamma(&self) -> ArrayView2<'_, Real> {
        self.gamma.view()
    }

    fn validate_input(&self, input: DenseFockInput<'_>, fock_len: Option<usize>) -> Result<()> {
        validate_dense_fock_input(
            input,
            fock_len,
            self.gamma.dim(),
            "MFX",
            "gamma",
            "AO gamma",
        )
    }
}

impl DenseFockContribution for MullikenFock {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        self.validate_input(input, Some(fock.len()))?;
        for spin in 0..input.nspin {
            if fock[spin].dim() != self.gamma.dim() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX Fock channel {spin} shape {:?} does not match AO gamma shape {:?}",
                    fock[spin].dim(),
                    self.gamma.dim()
                )));
            }
        }

        for spin in 0..input.nspin {
            let delta = mfx_fock_matrix(
                input.overlap.view(),
                input.density[spin].view(),
                self.gamma.view(),
            )?;
            fock[spin] += &delta;
        }
        Ok(())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        self.validate_input(input, None)?;
        let mut energy = 0.0;
        for spin in 0..input.nspin {
            let fock = mfx_fock_matrix(
                input.overlap.view(),
                input.density[spin].view(),
                self.gamma.view(),
            )?;
            energy += mfx_energy_from_fock(fock.view(), input.density[spin].view())?;
        }
        Ok(energy)
    }
}

/// Exchange term weights for the current g-xTB dense-Fock runtime.
///
/// `mfx` and `ofx` weight the separate Mulliken and onsite formulations.
/// `combined_exchange` weights the combined density-matrix exchange operator.
/// These formulations are mutually exclusive to prevent double-counting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbExchangeTermWeights {
    pub mfx: Real,
    pub ofx: Real,
    pub combined_exchange: Real,
    pub same_center_mfx: Real,
    pub open_shell_same_center_mfx: Real,
}

/// Explicit-coordinate and overlap-response components of the exchange derivative.
///
/// The x86 implementation writes the finite shell-gamma/Mulliken and
/// bond-order response through the explicit exchange-gradient target, while
/// its AO-overlap response is returned as a separate matrix and consumed by
/// the downstream overlap/Pulay owner.  The two Cartesian responses below are
/// the exact directional equivalents of those distinct binary destinations.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockDerivativeComponents {
    pub explicit_mulliken_bocorr_gradient: Array2<Real>,
    pub explicit_mulliken_bocorr_sigma: Array2<Real>,
    pub overlap_handoff_gradient: Array2<Real>,
    pub overlap_handoff_sigma: Array2<Real>,
    /// Symmetric AO adjoint seeded into the released wdensity target before
    /// the downstream H0 derivative traversal.
    pub overlap_handoff_adjoint: Array2<Real>,
}

/// Final-product KFOCK derivative used by normal runtime.
///
/// The direct Cartesian writer owns only the explicit gamma/Mulliken and BO
/// channels. The overlap channel stays as its independently required AO
/// adjoint and is consumed by the downstream H0/Pulay writer.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockRuntimeDerivative {
    pub explicit_mulliken_bocorr_gradient: Array2<Real>,
    pub explicit_mulliken_bocorr_sigma: Array2<Real>,
    pub overlap_handoff_adjoint: Array2<Real>,
}

/// Exclusive owner of the range-separated dense exchange surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbExchangeOwner {
    /// Evaluate Mulliken and onsite exchange contributions separately (SI Eqs. 153 and 159).
    SeparateMfxOfx,
    /// Evaluate the combined exchange operator with live onsite charge corrections.
    CombinedMfxOfx,
}

/// Exchange contribution excluded by the selected formulation.
///
/// This metadata reports the excluded contribution and its selection reason.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbInactiveExchangeTerm {
    pub name: &'static str,
    pub scale: Real,
    pub reason: &'static str,
}

const GXTB_INACTIVE_EXCHANGE_TERMS: [GxtbInactiveExchangeTerm; 1] = [GxtbInactiveExchangeTerm {
    name: "combined exchange",
    scale: 0.0,
    reason: "the separate MFX+OFX formulation is selected",
}];
const GXTB_NO_INACTIVE_EXCHANGE_TERMS: [GxtbInactiveExchangeTerm; 0] = [];

/// Runtime status of the dense K-Fock exchange path.
///
/// Availability, activation, and source policy are represented independently so
/// diagnostic provenance does not become a permanent runtime taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockRuntimeStatus {
    /// Whether the dense K-Fock contribution participates in the current Fock build.
    pub enabled: bool,
    /// Source policy when K-Fock runtime state is present; `None` means no runtime state.
    pub source: Option<GxtbKfockOnecenterSource>,
}

impl GxtbKfockRuntimeStatus {
    pub const fn available(self) -> bool {
        self.source.is_some()
    }
}

impl GxtbExchangeTermWeights {
    /// Default weights for exclusive combined-exchange evaluation.
    ///
    /// The released `get_kfock` cache owns the combined MFX/OFX surface. The
    /// paper MFX+OFX path remains available through [`Self::mfx_ofx_only`].
    pub fn production_defaults() -> Self {
        Self {
            mfx: 0.0,
            ofx: 0.0,
            combined_exchange: GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT,
            same_center_mfx: GXTB_SAME_CENTER_MFX_SCALE_DEFAULT,
            open_shell_same_center_mfx: GXTB_OPEN_SHELL_SAME_CENTER_MFX_SCALE_DEFAULT,
        }
    }

    /// Explicit MFX/OFX-only weights for tests and source diagnostics that do
    /// not carry recovered `get_kfock` runtime state.
    pub fn mfx_ofx_only() -> Self {
        Self {
            mfx: 1.0,
            ofx: 1.0,
            combined_exchange: 0.0,
            same_center_mfx: 1.0,
            open_shell_same_center_mfx: 1.0,
        }
    }

    /// Determine the active exchange owner after validating exclusivity.
    pub fn owner(self) -> Result<Option<GxtbExchangeOwner>> {
        let separate_active = self.mfx != 0.0 || self.ofx != 0.0;
        let combined_active = self.combined_exchange != 0.0;
        if separate_active && combined_active {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange ownership is exclusive: paper MFX/OFX weights ({}, {}) cannot be combined with released KFOCK weight {}",
                self.mfx, self.ofx, self.combined_exchange
            )));
        }
        Ok(match (separate_active, combined_active) {
            (true, false) => Some(GxtbExchangeOwner::SeparateMfxOfx),
            (false, true) => Some(GxtbExchangeOwner::CombinedMfxOfx),
            (false, false) => None,
            (true, true) => unreachable!(),
        })
    }

    fn validate(self, has_kfock_runtime: bool) -> Result<()> {
        for (name, value) in [
            ("MFX", self.mfx),
            ("OFX", self.ofx),
            ("recovered get_kfock Hadamard", self.combined_exchange),
            ("same-center MFX", self.same_center_mfx),
            (
                "open-shell same-center MFX",
                self.open_shell_same_center_mfx,
            ),
        ] {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB exchange term weight {name} must be finite, got {value}"
                )));
            }
        }
        self.owner()?;
        if self.combined_exchange != 0.0 && !has_kfock_runtime {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock Hadamard exchange needs recovered runtime state; got scale {}",
                self.combined_exchange
            )));
        }
        Ok(())
    }
}

fn gxtb_same_center_mfx_scale_for_input(
    input: DenseFockInput<'_>,
    term_weights: GxtbExchangeTermWeights,
) -> Real {
    if input.structure.periodic != PeriodicBoundary::None {
        return 1.0;
    }
    if input.nspin == 2 {
        term_weights.open_shell_same_center_mfx
    } else {
        term_weights.same_center_mfx
    }
}

fn gxtb_center_has_same_center_mfx_tensor(basis: &BasisSet, atom: usize) -> bool {
    let first_shell = basis.ish_at[atom];
    let nshell = basis.nsh_at[atom];
    (first_shell..first_shell + nshell).any(|ish| basis.nao_sh[ish] > 1)
}

pub(crate) fn gxtb_apply_same_center_mfx_scale(
    structure: &Structure,
    basis: &BasisSet,
    fock: &mut Array2<Real>,
    scale: Real,
) -> Result<()> {
    if scale == 1.0 {
        return Ok(());
    }
    if structure.elements.len() != structure.natoms || basis.ao2at.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB same-center MFX scaling needs {} structure elements and {} AO atom mappings, got {} and {}",
            structure.natoms,
            basis.nao,
            structure.elements.len(),
            basis.ao2at.len()
        )));
    }
    if fock.dim() != (basis.nao, basis.nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB same-center MFX scaling needs Fock shape ({},{}), got {:?}",
            basis.nao,
            basis.nao,
            fock.dim()
        )));
    }

    for mu in 0..basis.nao {
        let atom_mu = basis.ao2at[mu];
        if atom_mu >= structure.natoms || !gxtb_center_has_same_center_mfx_tensor(basis, atom_mu) {
            continue;
        }
        for nu in 0..basis.nao {
            if basis.ao2at[nu] == atom_mu {
                fock[[mu, nu]] *= scale;
            }
        }
    }
    Ok(())
}

fn gxtb_scaled_mfx_fock_for_density(
    input: DenseFockInput<'_>,
    gamma: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    term_weights: GxtbExchangeTermWeights,
) -> Result<Array2<Real>> {
    let mut fock = mfx_fock_matrix(input.overlap.view(), density, gamma)?;
    let same_center_scale = gxtb_same_center_mfx_scale_for_input(input, term_weights);
    gxtb_apply_same_center_mfx_scale(input.structure, input.basis, &mut fock, same_center_scale)?;
    Ok(fock)
}

/// Combined dense exchange contribution for the verified g-xTB paper terms.
///
/// This object composes SI Sec. 1.15 MFX and SI Sec. 1.16 OFX as one
/// `DenseFockContribution`. Table-backed production constructors exclusively
/// activate the released live-shell `get_kfock` owner. Paper MFX/OFX and the
/// fixed/Eq.156 KFOCK constructors remain explicit diagnostic APIs.
#[derive(Debug, Clone)]
pub struct Fock {
    local_response: Option<gxtb::local_response::LocalResponse>,
    storage: GxtbExchangeStorage,
    term_weights: GxtbExchangeTermWeights,
    /// Exact shell source committed by the latest successful `add_fock` call.
    ///
    /// The released post-SCF H0/q-vSZP writers consume this final-cycle source;
    /// rebuilding it from the accepted post-solve density changes the state.
    last_shell_potential_handoff: Option<Array1<Real>>,
    /// The energy evaluation immediately after an eigensolve constructs the
    /// released KFOCK AO cache for the accepted density. The next macrocycle's
    /// Fock build consumes that same density, overlap, and shell-charge source;
    /// retain the cache instead of replaying the full staged product graph.
    next_fock_cache: Option<GxtbNextFockCache>,
    /// GPU-owned full-Fock execution returns the matching exchange energy and
    /// final shell-response source before the next-cycle Fock is consumed.
    exchange_generation_result: Option<GxtbExchangeGenerationResult>,
    /// Products of the latest molecular energy evaluation that the nuclear
    /// gradient of the same density consumes. They outlive the SCF run and
    /// are used only when the gradient input matches their key.
    gradient_products: Option<Arc<GxtbRetainedGradientProducts>>,
}

#[derive(Debug)]
struct GxtbRetainedGradientProducts {
    key: GxtbGradientProductKey,
    spins: Vec<(Arc<GxtbExactAoBlocks>, KfockGradientProducts)>,
}

/// The density state whose products are retained: the SCF driver's
/// generation label (issued only while it owns an unchanged wavefunction), the
/// density storage it labelled, and the exact geometry and shell charges.
/// Comparing it costs O(atoms + shells); no matrix is hashed.
#[derive(Debug)]
struct GxtbGradientProductKey {
    generation: DenseFockStateGeneration,
    densities: Vec<(usize, usize)>,
    nao: usize,
    positions: Vec<[u64; 3]>,
    shell_charges: Option<Vec<u64>>,
}

impl GxtbGradientProductKey {
    fn new(input: DenseFockInput<'_>, generation: DenseFockStateGeneration) -> Self {
        Self {
            generation,
            densities: Self::density_storage(input),
            nao: input.basis.nao,
            positions: Self::positions(input),
            shell_charges: Self::shell_charges(input),
        }
    }

    /// Whether `input` reads the same labelled density storage at the same
    /// geometry and shell charges.
    fn matches(&self, input: DenseFockInput<'_>) -> bool {
        self.nao == input.basis.nao
            && self.densities == Self::density_storage(input)
            && self.positions == Self::positions(input)
            && self.shell_charges == Self::shell_charges(input)
    }

    fn density_storage(input: DenseFockInput<'_>) -> Vec<(usize, usize)> {
        input.density.iter().take(input.nspin)
            .map(|density| (density.as_ptr() as usize, density.len()))
            .collect()
    }

    fn positions(input: DenseFockInput<'_>) -> Vec<[u64; 3]> {
        input.structure.positions.iter()
            .map(|position| std::array::from_fn(|axis| position[axis].to_bits()))
            .collect()
    }

    fn shell_charges(input: DenseFockInput<'_>) -> Option<Vec<u64>> {
        input.charge_shell_charges
            .map(|charges| charges.iter().map(|charge| charge.to_bits()).collect())
    }
}

#[derive(Debug, Clone)]
enum GxtbExchangeStorage {    /// Explicit diagnostic/replay state may expose both paper matrices and an
    /// optional recovered KFOCK owner.
    Diagnostic {
        mfx: MullikenFock,
        ofx: gxtb::exchange::onsite::Fock,
        kfock: Option<GxtbKfockDenseFock>,
    },
    /// Normal released production owns KFOCK exclusively.
    Combined { kfock: GxtbKfockDenseFock },
}

#[derive(Debug, Clone)]
struct GxtbExchangeGenerationResult {
    generation: DenseFockStateGeneration,
    energy: Real,
    shell_potential_handoff: Array1<Real>,
}

#[derive(Debug, Clone)]
struct GxtbNextFockCache {
    generation: DenseFockStateGeneration,
    ao_caches: Vec<Array2<Real>>,
    scalar_responses: Vec<Array1<Real>>,
}

impl GxtbNextFockCache {
    fn matches(
        &self,
        generation: Option<DenseFockStateGeneration>,
        input: DenseFockInput<'_>,
    ) -> bool {
        generation == Some(self.generation)
            && self.ao_caches.len() == input.nspin
            && self.scalar_responses.len() == input.nspin
    }
}

impl Fock {
    pub(crate) fn with_local_response(mut self, table: Option<&gxtb::LocalResponseTable>, basis: &BasisSet, structure:&Structure, qeff:&[Real]) -> Result<Self> {
        if let Some(table) = table {
            if !self.uses_combined_exchange_topology() {
                return Err(Error::InvalidInput("local response requires the exclusive production exchange owner".into()));
            }
            self.local_response = Some(gxtb::local_response::LocalResponse::new(table, basis, structure, qeff)?);
        }
        Ok(self)
    }

    /// Publish the source read from the same resident SCF generation as X/P.
    /// The derivative ladder must consume this value without a host Fock rebuild.
    pub(crate) fn retain_resident_derivative_handoff(
        &mut self,
        handoff: &[f32],
        shell_count: usize,
    ) -> Result<()> {
        if handoff.len() != shell_count || handoff.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidInput(
                "resident exchange derivative handoff must be finite and match the shell count".into(),
            ));
        }
        self.last_shell_potential_handoff = Some(Array1::from_iter(handoff.iter().copied().map(Real::from)));
        Ok(())
    }

    pub fn new(mfx: MullikenFock, ofx: gxtb::exchange::onsite::Fock) -> Result<Self> {
        Self::with_term_weights(mfx, ofx, GxtbExchangeTermWeights::mfx_ofx_only())
    }

    pub fn with_term_weights(
        mfx: MullikenFock,
        ofx: gxtb::exchange::onsite::Fock,
        term_weights: GxtbExchangeTermWeights,
    ) -> Result<Self> {
        Self::with_optional_kfock(mfx, ofx, None, term_weights)
    }

    pub fn with_kfock_runtime(
        mfx: MullikenFock,
        ofx: gxtb::exchange::onsite::Fock,
        kfock: GxtbKfockDenseFock,
        term_weights: GxtbExchangeTermWeights,
    ) -> Result<Self> {
        Self::with_optional_kfock(mfx, ofx, Some(kfock), term_weights)
    }

    fn with_optional_kfock(
        mfx: MullikenFock,
        ofx: gxtb::exchange::onsite::Fock,
        kfock: Option<GxtbKfockDenseFock>,
        term_weights: GxtbExchangeTermWeights,
    ) -> Result<Self> {
        term_weights.validate(kfock.is_some())?;
        let mfx_nao = mfx.gamma().nrows();
        let ofx_nao = ofx.lambda().nrows();
        if mfx_nao != ofx_nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB combined MFX+OFX exchange needs matching AO dimensions, got MFX {mfx_nao} and OFX {ofx_nao}"
            )));
        }
        Ok(Self {
            local_response: None,
            storage: GxtbExchangeStorage::Diagnostic { mfx, ofx, kfock },
            term_weights,
            last_shell_potential_handoff: None,
            next_fock_cache: None,
            exchange_generation_result: None,
            gradient_products: None,
        })
    }

    /// Whether the exchange owner is the released exclusive KFOCK topology with no
    /// local-response correction. Only then is the closed-shell Fock a polynomial of
    /// degree at most two in the AO density (see `gxtb::fock_response`).
    pub(crate) fn supports_quadratic_density_response(&self) -> bool {
        self.uses_combined_exchange_topology() && self.local_response.is_none()
    }

    fn uses_combined_exchange_topology(&self) -> bool {
        self.term_weights.mfx == 0.0
            && self.term_weights.ofx == 0.0
            && self.term_weights.combined_exchange == 1.0
    }

    /// Return the previous energy state's cache and gradient products to the
    /// KFOCK matrix pool.
    fn recycle_previous_state(&mut self) {
        let cache = self.next_fock_cache.take();
        let products = self.gradient_products.take().and_then(|products| Arc::try_unwrap(products).ok());
        let Some(kfock) = self.kfock_mut() else { return };
        let pool = &kfock.matrix_pool;
        for matrix in cache.into_iter().flat_map(|cache| cache.ao_caches) {
            pool.recycle(matrix);
        }
        for (_, products) in products.into_iter().flat_map(|products| products.spins) {
            pool.recycle(products.density_overlap);
            pool.recycle(products.half_overlap_density_overlap);
            pool.recycle(products.first_product);
        }
    }

    /// The products of the latest labelled energy state, when `input` reads it.
    /// They are released either way: one gradient consumes them.
    fn take_retained_gradient_products(
        &mut self,
        input: DenseFockInput<'_>,
    ) -> Option<Arc<GxtbRetainedGradientProducts>> {
        self.gradient_products.take().filter(|retained| {
            retained.spins.len() == input.nspin && retained.key.matches(input)
        })
    }

    #[cfg(all(test, feature = "gxtb-audit"))]
    pub(crate) fn takes_retained_gradient_products_for_test(
        &mut self,
        input: DenseFockInput<'_>,
    ) -> bool {
        self.take_retained_gradient_products(input).is_some()
    }

    #[cfg(all(test, feature = "gxtb-audit"))]
    pub(crate) fn released_next_fock_cache_len_for_test(&self) -> Option<usize> {
        self.next_fock_cache
            .as_ref()
            .map(|cache| cache.ao_caches.len())
    }

    #[cfg(all(test, feature = "gxtb-audit"))]
    pub(crate) fn released_next_fock_identity_matrix_count_for_test(&self) -> Option<usize> {
        self.next_fock_cache.as_ref().map(|_| 0)
    }

    /// Build combined dense exchange from explicit MFX and OFX scalar inputs.
    pub fn from_gxtb_tables(
        structure: &Structure,
        basis: &BasisSet,
        reference_distances: ArrayView2<'_, Real>,
        parameters: gxtb::exchange::mulliken::Kernel,
        fock_exchange_fraction: Real,
    ) -> Result<Self> {
        let mfx =
            MullikenFock::from_gxtb_tables(structure, basis, reference_distances, parameters)?;
        let kfock = GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges(structure, basis)?;
        Self::with_optional_kfock(
            mfx,
            gxtb::exchange::onsite::Fock::from_gxtb_tables(
                structure,
                basis,
                fock_exchange_fraction,
            )?,
            Some(kfock),
            GxtbExchangeTermWeights::production_defaults(),
        )
    }

    /// Build combined dense exchange with recovered g-xTB defaults.
    ///
    /// The MFX side uses the recovered `R0_AB` construction and Eq. 149 kernel
    /// defaults; the OFX side uses the recovered one-center table scaled by
    /// `alpha = 0.15`, as in the x64 `add_exchange` constructor.
    pub fn from_gxtb_tables_with_gxtb_defaults(
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Self> {
        Self::from_gxtb_tables_with_gxtb_defaults_and_truncation(structure, basis, None)
    }

    pub(crate) fn from_gxtb_tables_with_gxtb_defaults_and_truncation(
        structure: &Structure,
        basis: &BasisSet,
        radii: Option<gxtb::GammaExchangeTruncation>,
    ) -> Result<Self> {
        let mfx = match radii {
            Some(radii) => MullikenFock::from_ao_gamma(periodic::ao_gamma_with_truncation(structure, basis, Some(radii))?)?,
            None => MullikenFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?,
        };
        let kfock = GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges_and_truncation(structure, basis, radii)?;
        Self::with_optional_kfock(
            mfx,
            gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?,
            Some(kfock),
            GxtbExchangeTermWeights::production_defaults(),
        )
    }

    pub(crate) fn from_gxtb_tables_with_gxtb_production_defaults_and_truncation(
        structure: &Structure,
        basis: &BasisSet,
        radii: Option<gxtb::GammaExchangeTruncation>,
    ) -> Result<Self> {
        let term_weights = GxtbExchangeTermWeights::production_defaults();
        term_weights.validate(true)?;
        Ok(Self {
            local_response: None,
            storage: GxtbExchangeStorage::Combined {
                kfock: GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges_and_truncation(
                    structure, basis, radii,
                )?,
            },
            term_weights,
            last_shell_potential_handoff: None,
            next_fock_cache: None,
            exchange_generation_result: None,
            gradient_products: None,
        })
    }

    pub fn mfx(&self) -> &MullikenFock {
        match &self.storage {
            GxtbExchangeStorage::Diagnostic { mfx, .. } => mfx,
            GxtbExchangeStorage::Combined { .. } => {
                panic!("released production exchange has no inactive MFX matrix")
            }
        }
    }

    pub fn ofx(&self) -> &gxtb::exchange::onsite::Fock {
        match &self.storage {
            GxtbExchangeStorage::Diagnostic { ofx, .. } => ofx,
            GxtbExchangeStorage::Combined { .. } => {
                panic!("released production exchange has no inactive OFX matrix")
            }
        }
    }

    fn ofx_mut(&mut self) -> &mut gxtb::exchange::onsite::Fock {
        match &mut self.storage {
            GxtbExchangeStorage::Diagnostic { ofx, .. } => ofx,
            GxtbExchangeStorage::Combined { .. } => {
                panic!("released production exchange has no inactive OFX matrix")
            }
        }
    }

    pub(crate) fn kfock(&self) -> Option<&GxtbKfockDenseFock> {
        match &self.storage {
            GxtbExchangeStorage::Diagnostic { kfock, .. } => kfock.as_ref(),
            GxtbExchangeStorage::Combined { kfock } => Some(kfock),
        }
    }

    fn kfock_mut(&mut self) -> Option<&mut GxtbKfockDenseFock> {
        match &mut self.storage {
            GxtbExchangeStorage::Diagnostic { kfock, .. } => kfock.as_mut(),
            GxtbExchangeStorage::Combined { kfock } => Some(kfock),
        }
    }

    #[cfg(feature = "webgpu")]
    pub(crate) fn prepare_resident_webgpu_metadata_f32(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<GxtbKfockDirectPreparedF32> {
        self.kfock_mut()
            .ok_or_else(|| Error::InvalidInput("resident KFOCK requires an active owner".into()))?
            .prepare_resident_webgpu_metadata_f32(structure, basis)
    }

    #[cfg(all(test, feature = "gxtb-audit"))]
    pub(crate) fn inactive_paper_matrix_count_for_test(&self) -> usize {
        match self.storage {
            GxtbExchangeStorage::Diagnostic { .. } => 2,
            GxtbExchangeStorage::Combined { .. } => 0,
        }
    }

    pub fn term_weights(&self) -> GxtbExchangeTermWeights {
        self.term_weights
    }

    /// Active exclusive exchange owner for this runtime.
    pub fn exchange_owner(&self) -> Result<Option<GxtbExchangeOwner>> {
        self.term_weights.owner()
    }

    /// Report K-Fock availability, activation, and source semantics independently.
    pub fn kfock_runtime_status(&self) -> GxtbKfockRuntimeStatus {
        let source = self.kfock().map(GxtbKfockDenseFock::onecenter_source);
        GxtbKfockRuntimeStatus {
            enabled: source.is_some() && self.term_weights.combined_exchange != 0.0,
            source,
        }
    }

    /// Partition the released exchange scalar by AO column (one half of P times K).
    pub(crate) fn accumulate_energy_by_atom(
        &mut self,
        input: DenseFockInput<'_>,
        energies: &mut Array1<Real>,
    ) -> Result<()> {
        if !self.uses_combined_exchange_topology() {
            return Err(Error::UnsupportedProperty(
                "atomwise exchange requires the production KFOCK model".into(),
            ));
        }
        let kernel = self
            .kfock_mut()
            .ok_or_else(|| Error::InvalidInput("missing KFOCK kernel".into()))?;
        kernel.refresh_live_shell_charge_source_from_input(input, true)?;
        for density in &input.density[..input.nspin] {
            let blocks = kernel.exact_blocks_for_density(density.view(), input.overlap.view())?;
            let (fock, _) = kernel.production_cache_and_scalar_response_with_nspin_and_exact_blocks(
                input.structure,
                input.basis,
                input.overlap.view(),
                density.view(),
                input.nspin,
                Some(&blocks),
            )?;
            for (ao, &atom) in input.basis.ao2at.iter().enumerate() {
                energies[atom] += 0.5 * density.column(ao).dot(&fock.column(ao));
            }
        }
        if let Some(local) = &self.local_response {
            local.accumulate_energy_by_atom(
                input.basis,
                input.overlap,
                &input.density[..input.nspin],
                energies,
            )?;
        }
        Ok(())
    }

    /// Evaluate named MFX/OFX scalar pieces for an explicit AO density.
    ///
    /// This is a diagnostics-only public wrapper around the same internal
    /// dense-Fock input consumed by the SCF driver.  It is intentionally shaped
    /// for binary-restart parity: callers provide the already-built overlap
    /// matrix and density channels, while this method keeps the `DenseFockInput`
    /// type crate-local.
    pub fn component_energy_for_density(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
    ) -> Result<Energy> {
        self.component_energy_for_density_with_shell_charges(
            structure, basis, overlap, density, nspin, None,
        )
    }

    /// Evaluate named MFX/OFX/recovered scalar pieces with live shell charges.
    ///
    /// This is the diagnostics-side equivalent of the SCF dense-Fock hook: the
    /// recovered `get_kfock` branch consumes the charge-channel shell charges
    /// produced from the same density state.
    pub fn component_energy_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
    ) -> Result<Energy> {
        let input = DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        };
        self.component_energy_for_input(input)
    }

    fn component_energy_for_input(&mut self, input: DenseFockInput<'_>) -> Result<Energy> {
        let mut e_mfx = 0.0;
        let mut e_mfx_same_center = 0.0;
        let mut e_mfx_offsite = 0.0;
        let mut e_ofx = 0.0;
        let mut e_ofx_offdiagonal_pair = 0.0;
        let mut e_ofx_rotational_shell = 0.0;

        if self.term_weights.mfx != 0.0 || self.term_weights.ofx != 0.0 {
            for spin in 0..input.nspin {
                let density = input.density[spin].view();
                if self.term_weights.mfx != 0.0 {
                    let mfx_fock = gxtb_scaled_mfx_fock_for_density(
                        input,
                        self.mfx().gamma.view(),
                        density,
                        self.term_weights,
                    )?;
                    let mfx_partition = mfx_energy_from_fock_partitioned_by_atom(
                        input.basis,
                        mfx_fock.view(),
                        density,
                    )?;
                    e_mfx += mfx_partition.total;
                    e_mfx_same_center += mfx_partition.same_center;
                    e_mfx_offsite += mfx_partition.offsite;
                }

                if self.term_weights.ofx != 0.0 {
                    let dual_density = ofx_dual_density(input.overlap.view(), density)?;
                    let ofx_assembly =
                        ofx_energy_assembly(input.basis, dual_density.view(), self.ofx().lambda())?;
                    e_ofx += ofx_assembly.total;
                    e_ofx_offdiagonal_pair += ofx_assembly.offdiagonal_pair_energy;
                    e_ofx_rotational_shell += ofx_assembly.rotational_shell_energy;
                }
            }
        }

        let combined_weight = self.term_weights.combined_exchange;
        let mut e_combined = kfock_hadamard_energy(self.kfock_mut(), input, combined_weight)?;
        if let Some(local) = &self.local_response {
            e_combined += local.energy(input.overlap, &input.density[..input.nspin])?;
        }
        let separate_exchange_total = self.term_weights.mfx * e_mfx + self.term_weights.ofx * e_ofx;
        let total = separate_exchange_total + self.term_weights.combined_exchange * e_combined;
        Ok(Energy {
            mfx: e_mfx,
            mfx_same_center: e_mfx_same_center,
            mfx_offsite: e_mfx_offsite,
            ofx: e_ofx,
            ofx_offdiagonal_pair: e_ofx_offdiagonal_pair,
            ofx_rotational_shell: e_ofx_rotational_shell,
            same_center_onsite_handoff: e_mfx_same_center + e_ofx,
            combined_exchange: e_combined,
            total,
            separate_exchange_total,
        })
    }

    /// Exchange branches omitted by this particular object.
    ///
    /// Whole-SCF default constructors and MFX/OFX-only diagnostics both keep the
    /// recovered K-Fock replay branch visible as inactive.  Explicit diagnostic
    /// constructors with nonzero recovered K-Fock weight return an empty list.
    pub fn inactive_exchange_terms(&self) -> &'static [GxtbInactiveExchangeTerm] {
        if self.kfock().is_some() && self.term_weights.combined_exchange != 0.0 {
            &GXTB_NO_INACTIVE_EXCHANGE_TERMS
        } else {
            &GXTB_INACTIVE_EXCHANGE_TERMS
        }
    }

    /// Evaluate the recovered explicit MFX/OFX fixed-density nuclear derivative.
    ///
    /// This public diagnostic mirrors the final-gradient dense-Fock hook for
    /// SI Secs. 1.15-1.16. It intentionally returns only the MFX/OFX paper
    /// terms; the separately recovered `get_kfock` Hadamard clusters are not
    /// part of this derivative surface.
    pub fn mfx_ofx_gradient_sigma_for_density(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        add_mfx_ofx_gradient_sigma_for_input(
            self.mfx(),
            self.ofx(),
            DenseFockInput {
                structure,
                basis,
                overlap,
                density,
                nspin,
                charge_shell_charges: None,
            },
            &mut gradient,
            &mut sigma,
            self.term_weights.mfx,
            self.term_weights.ofx,
        )?;
        Ok((gradient, sigma))
    }

    /// Evaluate the complete active dense-exchange gradient surface.
    ///
    /// This includes the paper MFX/OFX terms and, when this object carries an
    /// active recovered runtime, the decompile-backed `get_kfock` Hadamard
    /// clusters.  The latter needs the live charge-channel shell charges used by
    /// the SCF dense-Fock hook.
    pub fn exchange_gradient_sigma_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let input = DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        };
        add_mfx_ofx_gradient_sigma_for_input(
            self.mfx(),
            self.ofx(),
            input,
            &mut gradient,
            &mut sigma,
            self.term_weights.mfx,
            self.term_weights.ofx,
        )?;
        let combined_weight = self.term_weights.combined_exchange;
        add_kfock_hadamard_gradient_sigma_for_input(
            self.kfock_mut(),
            input,
            &mut gradient,
            &mut sigma,
            combined_weight,
        )?;
        Ok((gradient, sigma))
    }

    /// Evaluate the two released `get_kgrad` derivative destinations.
    ///
    /// This API is intentionally restricted to the exclusive released KFOCK
    /// owner. Paper MFX/OFX diagnostics have a different derivative contract
    /// and must not be folded into this handoff.
    pub fn kfock_derivative_split_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
    ) -> Result<GxtbKfockDerivativeComponents> {
        if self.term_weights.mfx != 0.0 || self.term_weights.ofx != 0.0 {
            return Err(Error::InvalidInput(format!(
                "released get_kgrad derivative split requires exclusive KFOCK ownership, got MFX/OFX weights ({}, {})",
                self.term_weights.mfx, self.term_weights.ofx
            )));
        }
        let input = DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        };
        let transverse_derivative=self.local_response.as_ref().and_then(|r|r.transverse.as_ref())
            .map(|r|r.derivatives(&density[..nspin])).transpose()?;
        let local_overlap = if let Some(local) = &self.local_response {
            let mut value = Array2::zeros(overlap.dim());
            local.add_overlap_adjoint(overlap, &density[..nspin], &mut value, -1.0)?;
            Some(value)
        } else { None };
        let combined_weight = self.term_weights.combined_exchange;
        let kfock = self.kfock_mut().ok_or_else(|| {
            Error::InvalidInput(
                "released get_kgrad derivative split is missing recovered KFOCK runtime state"
                    .to_string(),
            )
        })?;
        let collect_timing =
            diagnostic_env_var_os!("TB_DEBUG_GXTB_EXCHANGE_DERIV_TIMING").is_some();
        let total_started = collect_timing.then(crate::time::Instant::now);
        let stage_started = collect_timing.then(crate::time::Instant::now);
        kfock.refresh_live_shell_charge_source_from_input(input, true)?;
        kfock.validate_input(input, None)?;
        let prepared_density_evaluations = kfock_density_evaluations_for_input(kfock, input)?;
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=prepare total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let mut overlap_handoff_adjoint = kfock_overlap_handoff_adjoint_for_input(
            kfock,
            input,
            combined_weight,
            Some(&prepared_density_evaluations),
        )?;
        if let Some(local_overlap) = local_overlap {
            overlap_handoff_adjoint += &local_overlap;
        }
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=overlap_adjoint total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        if structure.periodic != PeriodicBoundary::None {
            // The explicit 3D workers do not consume the get_kgrad matrices,
            // but the normal driver retains the overlap matrix in wdensity.
            // Its subsequent orbital DGEMM uses beta=1, so H0 consumes the
            // accumulated AO adjoint.
            let (mut explicit_gradient, mut explicit_sigma) = if kfock.gamma_exchange_truncation.is_some() {
                let compact = kfock_gradient_intermediates_for_input(kfock, input)?;
                kfock_explicit_adjoint_gradient_sigma_for_compact_input(
                    input, combined_weight, &compact, kfock.gamma_exchange_truncation,
                )?
            } else {
                (Array2::zeros((structure.natoms, 3)), Array2::zeros((3, 3)))
            };
            if let Some((gradient, sigma, _)) = transverse_derivative {
                explicit_gradient += &gradient;
                explicit_sigma += &sigma;
            }
            return Ok(GxtbKfockDerivativeComponents {
                explicit_mulliken_bocorr_gradient: explicit_gradient,
                explicit_mulliken_bocorr_sigma: explicit_sigma,
                overlap_handoff_gradient: Array2::zeros((structure.natoms, 3)),
                overlap_handoff_sigma: Array2::zeros((3, 3)),
                overlap_handoff_adjoint,
            });
        }
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let (explicit_mulliken_bocorr_gradient, explicit_mulliken_bocorr_sigma) =
            kfock_hadamard_gradient_sigma_for_prepared_input_channel(
                kfock,
                input,
                combined_weight,
                GxtbKfockDerivativeChannel::ExplicitMullikenBocorr,
                Some(&prepared_density_evaluations),
            )?;
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=explicit total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let (overlap_handoff_gradient, overlap_handoff_sigma) =
            kfock_hadamard_gradient_sigma_for_prepared_input_channel(
                kfock,
                input,
                combined_weight,
                GxtbKfockDerivativeChannel::OverlapHandoff,
                Some(&prepared_density_evaluations),
            )?;
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=overlap total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        if let Some(started) = total_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_TIMING total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        let mut explicit_mulliken_bocorr_gradient=explicit_mulliken_bocorr_gradient;
        let mut explicit_mulliken_bocorr_sigma=explicit_mulliken_bocorr_sigma;
        if let Some((g,s,_))=transverse_derivative {explicit_mulliken_bocorr_gradient+=&g;explicit_mulliken_bocorr_sigma+=&s;}
        Ok(GxtbKfockDerivativeComponents {
            explicit_mulliken_bocorr_gradient,
            explicit_mulliken_bocorr_sigma,
            overlap_handoff_gradient,
            overlap_handoff_sigma,
            overlap_handoff_adjoint,
        })
    }

    /// Evaluate only the final-product destinations consumed by normal
    /// runtime: the direct explicit writer plus the AO overlap adjoint handed
    /// to the downstream H0/Pulay owner.
    pub fn kfock_runtime_derivative_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
    ) -> Result<GxtbKfockRuntimeDerivative> {
        let transverse_derivative=self.local_response.as_ref().and_then(|r|r.transverse.as_ref())
            .map(|r|r.derivatives(&density[..nspin])).transpose()?;
        if self.term_weights.mfx != 0.0 || self.term_weights.ofx != 0.0 {
            return Err(Error::InvalidInput(format!(
                "released get_kgrad runtime derivative requires exclusive KFOCK ownership, got MFX/OFX weights ({}, {})",
                self.term_weights.mfx, self.term_weights.ofx
            )));
        }
        let input = DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        };
        let collect_timing =
            diagnostic_env_var_os!("TB_DEBUG_GXTB_EXCHANGE_DERIV_TIMING").is_some();
        let total_started = collect_timing.then(crate::time::Instant::now);
        let stage_started = collect_timing.then(crate::time::Instant::now);
        // The SCF energy evaluation of this exact density already formed
        // every product below; rebuild them only for any other input.
        let retained = self.take_retained_gradient_products(input);
        let kfock = self.kfock_mut().ok_or_else(|| {
            Error::InvalidInput(
                "released get_kgrad runtime derivative is missing recovered KFOCK state"
                    .to_string(),
            )
        })?;
        kfock.refresh_live_shell_charge_source_from_input(input, true)?;
        kfock.validate_input(input, None)?;
        let gamma_exchange_truncation = kfock.gamma_exchange_truncation;
        let rebuilt = match retained {
            Some(_) => Vec::new(),
            None => kfock_gradient_intermediates_for_input(kfock, input)?,
        };
        let rebuilt_first = rebuilt
            .iter()
            .map(|spin| spin.first_product(overlap.view()))
            .collect::<Result<Vec<_>>>()?;
        let (prepared_density_evaluations, first_products): (Vec<_>, Vec<_>) = match &retained {
            Some(retained) => retained
                .spins
                .iter()
                .map(|(blocks, products)| {
                    (KfockSpinProducts::retained(blocks, products), products.first_product.view())
                })
                .unzip(),
            None => rebuilt
                .iter()
                .zip(&rebuilt_first)
                .map(|(spin, first)| (spin.products(), first.view()))
                .unzip(),
        };
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=runtime.prepare reused={} total_ms={:.3}",
                retained.is_some(),
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let mut overlap_handoff_adjoint = kfock_overlap_handoff_adjoint(
            input,
            self.term_weights.combined_exchange,
            &prepared_density_evaluations,
            &first_products,
        )?;
        if let Some(local) = &self.local_response {
            local.add_overlap_adjoint(overlap, &density[..nspin], &mut overlap_handoff_adjoint, -1.0)?;
        }
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=runtime.overlap_adjoint total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let (explicit_mulliken_bocorr_gradient, explicit_mulliken_bocorr_sigma) =
            if matches!(structure.periodic, PeriodicBoundary::None | PeriodicBoundary::Bulk) {
                kfock_explicit_adjoint_gradient_sigma(
                    input,
                    self.term_weights.combined_exchange,
                    &prepared_density_evaluations,
                    gamma_exchange_truncation,
                )?
            } else {
                (Array2::zeros((structure.natoms, 3)), Array2::zeros((3, 3)))
            };
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=runtime.scalar_adjoint_gradient total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        if let Some(started) = total_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=explicit_plus_overlap_handoff total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        let mut explicit_mulliken_bocorr_gradient=explicit_mulliken_bocorr_gradient;
        let mut explicit_mulliken_bocorr_sigma=explicit_mulliken_bocorr_sigma;
        if let Some((g,s,_))=transverse_derivative {explicit_mulliken_bocorr_gradient+=&g;explicit_mulliken_bocorr_sigma+=&s;}
        Ok(GxtbKfockRuntimeDerivative {
            explicit_mulliken_bocorr_gradient,
            explicit_mulliken_bocorr_sigma,
            overlap_handoff_adjoint,
        })
    }

    /// Directional derivative of the active dense-exchange scalar with respect
    /// to a supplied AO-overlap source derivative.
    ///
    /// This is the q-vSZP basis-response counterpart of the nuclear-gradient
    /// hook: geometry and MFX gamma tables are held fixed, while the overlap
    /// matrix inside MFX, OFX, and the recovered `get_kfock` Hadamard clusters
    /// is differentiated analytically.
    pub(crate) fn overlap_directional_derivative_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
        overlap_derivative: &Array2<Real>,
    ) -> Result<Real> {
        let values = self.overlap_directional_derivatives_for_density_with_shell_charges(
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
            std::slice::from_ref(overlap_derivative),
        )?;
        values.into_iter().next().ok_or_else(|| {
            Error::InvalidInput("g-xTB single overlap derivative returned no value".to_string())
        })
    }

    /// Batched form of the frozen-qsh overlap handoff used by q-vSZP
    /// coefficient response.  Every direction shares the same accepted
    /// density, overlap, shell charges, and dense replay; preparing those
    /// invariants once avoids rebuilding the complete KFOCK state per atom.
    pub(crate) fn overlap_directional_derivatives_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
        overlap_derivatives: &[Array2<Real>],
    ) -> Result<Vec<Real>> {
        let nao = basis.nao();
        if overlap.dim() != (nao, nao)
            || overlap_derivatives
                .iter()
                .any(|derivative| derivative.dim() != (nao, nao))
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB batched exchange overlap derivatives need overlap/dS shape ({nao},{nao})"
            )));
        }
        if density.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "g-xTB batched exchange overlap derivative requested {nspin} spin channels but only {} are available",
                density.len()
            )));
        }
        let input = DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        };
        let prepared_density_evaluations = if self.term_weights.combined_exchange != 0.0 {
            let kfock = self.kfock_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB batched overlap derivative is missing recovered KFOCK state".to_string(),
                )
            })?;
            kfock.refresh_live_shell_charge_source_from_input(input, true)?;
            kfock.validate_input(input, None)?;
            Some(kfock_density_evaluations_for_input(kfock, input)?)
        } else {
            None
        };
        let mut combined_overlap_adjoint = if self.term_weights.combined_exchange != 0.0 {
            let kfock = self.kfock().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB batched overlap derivative lost recovered KFOCK state".to_string(),
                )
            })?;
            Some(kfock_overlap_handoff_adjoint_for_input(
                kfock,
                input,
                self.term_weights.combined_exchange,
                prepared_density_evaluations.as_deref(),
            )?)
        } else {
            None
        };
        if let (Some(local), Some(adjoint)) = (&self.local_response, combined_overlap_adjoint.as_mut()) {
            local.add_overlap_adjoint(overlap, &density[..nspin], adjoint, -1.0)?;
        }
        let zero_gamma_derivative = Array2::<Real>::zeros((nao, nao));
        let zero_lambda_derivative = Array2::<Real>::zeros((nao, nao));
        let mut values = Vec::with_capacity(overlap_derivatives.len());

        for overlap_derivative in overlap_derivatives {
            let mut directional_derivative = 0.0;
            for spin in 0..nspin {
                let channel_density = density[spin].view();
                if channel_density.dim() != (nao, nao) {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB batched overlap derivative density channel {spin} has shape {:?}, expected ({nao},{nao})",
                        channel_density.dim()
                    )));
                }
                if self.term_weights.mfx != 0.0 {
                    let derivative = mfx_fock_matrix_coordinate_derivative(
                        overlap.view(),
                        channel_density,
                        self.mfx().gamma.view(),
                        overlap_derivative.view(),
                        zero_gamma_derivative.view(),
                    )?;
                    directional_derivative += self.term_weights.mfx
                        * mfx_energy_from_fock(derivative.fock_derivative.view(), channel_density)?;
                }
                if self.term_weights.ofx != 0.0 {
                    let dual_density = ofx_dual_density(overlap.view(), channel_density)?;
                    let dual_derivative =
                        ofx_dual_density_derivative(channel_density, overlap_derivative.view())?;
                    directional_derivative += self.term_weights.ofx
                        * ofx_energy_directional_derivative(
                            basis,
                            dual_density.view(),
                            dual_derivative.view(),
                            self.ofx().lambda(),
                            zero_lambda_derivative.view(),
                        )?;
                }
            }
            if self.term_weights.combined_exchange != 0.0 {
                // The released x86 get_kgrad matrix is the negative
                // overlap-energy adjoint. O11.6 independently gates both its
                // captured matrix and this contraction against the complete
                // forward directional replay at 1e-12.
                directional_derivative -= combined_overlap_adjoint
                    .as_ref()
                    .expect("prepared recovered overlap adjoint")
                    .iter()
                    .zip(overlap_derivative.iter())
                    .map(|(adjoint, derivative)| adjoint * derivative)
                    .sum::<Real>();
            }
            values.push(directional_derivative);
        }
        Ok(values)
    }

    /// Complete fixed-density exchange overlap derivative.
    ///
    /// The direct released `get_kgrad` overlap destination freezes its live
    /// shell-charge cache.  The complementary `vsh_exchange * dqsh/dS` term
    /// is handed to the finalized H0 potential writer.  This method sums both
    /// destinations for isolated scalar/diagnostic gates; normal runtime keeps
    /// them separate so each writer executes exactly once.
    pub(crate) fn complete_overlap_directional_derivative_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
        overlap_derivative: &Array2<Real>,
    ) -> Result<Real> {
        let sources = self.source_generator_for_density_with_shell_charges(
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        )?;
        let mut derivative = self.overlap_directional_derivative_for_density_with_shell_charges(
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
            overlap_derivative,
        )?;
        let charge_density = density.iter().take(nspin).fold(
            Array2::<Real>::zeros((basis.nao(), basis.nao())),
            |sum, channel| sum + channel,
        );
        for mu in 0..basis.nao() {
            let shell_potential = sources.vsh_exchange[[basis.ao2sh[mu], 0]];
            for nu in 0..basis.nao() {
                derivative -=
                    shell_potential * charge_density[[mu, nu]] * overlap_derivative[[nu, mu]];
            }
        }
        Ok(derivative)
    }

    /// Evaluate the recovered exchange source generator for explicit density channels.
    ///
    /// The returned object is the binary handoff shape used by the SCF caller:
    /// a shell-potential channel `vsh_exchange` and a dense AO-cache channel
    /// `kao_exchange`.  The MFX and OFX paper/table paths produce the dense
    /// AO source directly; therefore the scalar shell source is exactly zero
    /// for this branch.  A non-zero `vsh_exchange` would belong to a separate
    /// shell-potential exchange branch, not to SI Secs. 1.15-1.16 MFX/OFX.
    pub fn source_generator_for_density(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
    ) -> Result<SourceGeneratorOutput> {
        if self.term_weights.combined_exchange != 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange source generator needs charge-channel shell charges for active recovered get_kfock Hadamard scale {}; use source_generator_for_density_with_shell_charges",
                self.term_weights.combined_exchange
            )));
        }
        gxtb_exchange_source_generator_from_ao_tables(
            structure,
            basis,
            overlap,
            density,
            nspin,
            self.mfx().gamma(),
            self.ofx().lambda(),
            self.term_weights,
        )
    }

    /// Evaluate the exchange source generator with the live shell-charge source
    /// required by the active recovered `get_kfock` branch.
    pub fn source_generator_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
    ) -> Result<SourceGeneratorOutput> {
        let mut output = gxtb_exchange_source_generator_from_ao_tables(
            structure,
            basis,
            overlap,
            density,
            nspin,
            self.mfx().gamma(),
            self.ofx().lambda(),
            GxtbExchangeTermWeights {
                mfx: self.term_weights.mfx,
                ofx: self.term_weights.ofx,
                combined_exchange: 0.0,
                same_center_mfx: self.term_weights.same_center_mfx,
                open_shell_same_center_mfx: self.term_weights.open_shell_same_center_mfx,
            },
        )?;
        let scale = self.term_weights.combined_exchange;
        if scale == 0.0 {
            return Ok(output);
        }

        let charge_qsh = charge_shell_charges.ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB released exchange scalar response needs charge-channel shell charges"
                    .to_string(),
            )
        })?;
        let scalar_fields =
            gxtb_onsite_exchange_cache_from_shell_charges(structure, basis, charge_qsh)?;
        let spin_scale = gxtb_get_kfock_spin_scale(nspin)?;
        let mut scalar_response = Array1::<Real>::zeros(basis.nsh);
        for channel_density in density.iter().take(nspin) {
            scalar_response += &gxtb_kfock_shell_charge_response(
                basis,
                channel_density.view(),
                overlap.view(),
                &scalar_fields,
                spin_scale,
            )?;
        }
        output.vsh_exchange.column_mut(0).assign(&scalar_response);

        let mut assembled_result = (0..nspin)
            .map(|_| Array2::zeros((basis.nao(), basis.nao())))
            .collect::<Vec<_>>();
        add_scaled_kfock_hadamard_contribution(
            self.kfock_mut(),
            DenseFockInput {
                structure,
                basis,
                overlap,
                density,
                nspin,
                charge_shell_charges,
            },
            &mut assembled_result,
            scale,
        )?;
        if let Some(local) = &self.local_response {
            local.add_fock(overlap, &density[..nspin], &mut assembled_result)?;
        }
        for spin in 0..nspin {
            output.kao_exchange[spin] += &assembled_result[spin];
            output.combined_exchange[spin].assign(&assembled_result[spin]);
        }
        Ok(output)
    }
}

/// Explicit recovered source-generator output for g-xTB exchange.
///
/// `vsh_exchange` is the shell-potential source later converted to an AO scalar
/// Fock shift by `-1/2 S_mu,nu (vsh_sh(mu)+vsh_sh(nu))`.  `kao_exchange` is the
/// dense AO exchange cache added directly to the Hamiltonian.  For the verified
/// SI Secs. 1.15-1.16 branch, all active exchange source is dense AO exchange.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceGeneratorOutput {
    pub vsh_exchange: Array2<Real>,
    pub kao_exchange: Vec<Array2<Real>>,
    pub mfx_assemblies: Vec<GxtbMfxFockComponents>,
    pub ofx_dual_density: Vec<Array2<Real>>,
    pub ofx_assemblies: Vec<GxtbOfxFockComponents>,
    pub combined_exchange: Vec<Array2<Real>>,
}

/// Build the exchange source generator from recovered g-xTB MFX/OFX tables.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_exchange_source_generator_from_gxtb_tables(
    structure: &Structure,
    basis: &BasisSet,
    overlap: &Array2<Real>,
    density: &[Array2<Real>],
    nspin: usize,
) -> Result<SourceGeneratorOutput> {
    let mfx = MullikenFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?;
    let ofx = gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?;
    gxtb_exchange_source_generator_from_ao_tables(
        structure,
        basis,
        overlap,
        density,
        nspin,
        mfx.gamma(),
        ofx.lambda(),
        GxtbExchangeTermWeights::mfx_ofx_only(),
    )
}

/// Build the exchange source generator from explicit AO-expanded MFX/OFX tables.
pub fn gxtb_exchange_source_generator_from_ao_tables(
    structure: &Structure,
    basis: &BasisSet,
    overlap: &Array2<Real>,
    density: &[Array2<Real>],
    nspin: usize,
    gamma: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
    term_weights: GxtbExchangeTermWeights,
) -> Result<SourceGeneratorOutput> {
    term_weights.validate(term_weights.combined_exchange != 0.0)?;
    if term_weights.combined_exchange != 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source generator does not yet expose recovered get_kfock Hadamard source fields at non-zero scale {}",
            term_weights.combined_exchange
        )));
    }
    let nao = basis.nao();
    if structure.natoms != basis.nsh_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source generator structure/basis atom count mismatch: {} atoms, {} basis atom shell counts",
            structure.natoms,
            basis.nsh_at.len()
        )));
    }
    if nspin > density.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source generator requested {nspin} spin channels but only {} density matrices were supplied",
            density.len()
        )));
    }
    if overlap.dim() != (nao, nao) || gamma.dim() != (nao, nao) || lambda.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source generator needs overlap/gamma/lambda shapes ({nao},{nao}), got {:?}, {:?}, {:?}",
            overlap.dim(),
            gamma.dim(),
            lambda.dim()
        )));
    }

    let mut kao_exchange = Vec::with_capacity(nspin);
    let mut mfx_assemblies = Vec::with_capacity(nspin);
    let mut ofx_dual_density_sources = Vec::with_capacity(nspin);
    let mut ofx_assemblies = Vec::with_capacity(nspin);
    let mut combined_exchange = Vec::with_capacity(nspin);

    for spin in 0..nspin {
        if density[spin].dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange source generator density channel {spin} shape {:?} does not match ({nao},{nao})",
                density[spin].dim()
            )));
        }
    }

    // The released binary calls only the exclusive KFOCK owner on the default
    // path (pinned by `released_exchange_call_topology.json`).  Preserve typed
    // zero source channels for downstream consumers without constructing the
    // inactive paper MFX/OFX intermediates.
    if term_weights.mfx == 0.0 && term_weights.ofx == 0.0 {
        return Ok(SourceGeneratorOutput {
            vsh_exchange: Array2::zeros((basis.nsh, nspin)),
            kao_exchange: (0..nspin).map(|_| Array2::zeros((nao, nao))).collect(),
            mfx_assemblies: Vec::new(),
            ofx_dual_density: Vec::new(),
            ofx_assemblies: Vec::new(),
            combined_exchange: (0..nspin).map(|_| Array2::zeros((nao, nao))).collect(),
        });
    }

    let source_input = DenseFockInput {
        structure,
        basis,
        overlap,
        density,
        nspin,
        charge_shell_charges: None,
    };
    let same_center_scale = gxtb_same_center_mfx_scale_for_input(source_input, term_weights);

    {
        for spin in 0..nspin {
            let mut mfx = mfx_fock_matrix_assembly(overlap.view(), density[spin].view(), gamma)?;
            gxtb_apply_same_center_mfx_scale(structure, basis, &mut mfx.fock, same_center_scale)?;
            let dual_density = ofx_dual_density(overlap.view(), density[spin].view())?;
            let ofx = ofx_fock_matrix_assembly(basis, overlap.view(), dual_density.view(), lambda)?;

            let mut kao = mfx.fock.mapv(|value| term_weights.mfx * value);
            kao += &ofx.fock.mapv(|value| term_weights.ofx * value);

            mfx_assemblies.push(mfx);
            ofx_dual_density_sources.push(dual_density);
            ofx_assemblies.push(ofx);
            combined_exchange.push(Array2::zeros((nao, nao)));
            kao_exchange.push(kao);
        }
    }

    Ok(SourceGeneratorOutput {
        vsh_exchange: Array2::zeros((basis.nsh, nspin)),
        kao_exchange,
        mfx_assemblies,
        ofx_dual_density: ofx_dual_density_sources,
        ofx_assemblies,
        combined_exchange,
    })
}

/// Apply recovered exchange sources to AO Fock matrices.
///
/// This mirrors the binary output-boundary semantics: the shell scalar source
/// contributes through the usual potential path with a minus sign, while the
/// dense AO cache is added directly.
pub fn gxtb_apply_exchange_sources_to_fock(
    basis: &BasisSet,
    overlap: &Array2<Real>,
    sources: &SourceGeneratorOutput,
    fock: &mut [Array2<Real>],
    nspin: usize,
) -> Result<()> {
    let nao = basis.nao();
    if nspin > fock.len() || nspin > sources.kao_exchange.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source application requested {nspin} spin channels but has {} Fock and {} K_AO channels",
            fock.len(),
            sources.kao_exchange.len()
        )));
    }
    if overlap.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source application overlap shape {:?} does not match ({nao},{nao})",
            overlap.dim()
        )));
    }
    if sources.vsh_exchange.dim() != (basis.nsh, nspin) {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source application vsh shape {:?} does not match ({},{nspin})",
            sources.vsh_exchange.dim(),
            basis.nsh
        )));
    }

    for spin in 0..nspin {
        if fock[spin].dim() != (nao, nao) || sources.kao_exchange[spin].dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange source application channel {spin} needs Fock/K_AO shape ({nao},{nao}), got {:?} and {:?}",
                fock[spin].dim(),
                sources.kao_exchange[spin].dim()
            )));
        }
        fock[spin] += &sources.kao_exchange[spin];
        for mu in 0..nao {
            let sh_mu = basis.ao2sh[mu];
            for nu in 0..nao {
                let sh_nu = basis.ao2sh[nu];
                fock[spin][[mu, nu]] -= 0.5
                    * overlap[[mu, nu]]
                    * (sources.vsh_exchange[[sh_mu, spin]] + sources.vsh_exchange[[sh_nu, spin]]);
            }
        }
    }
    Ok(())
}

/// Apply charge/magnetization exchange sources to physical alpha/beta Fock
/// matrices.
///
/// The released source boundary stores scalar columns as charge and
/// magnetization. Dense KFOCK matrices are already spin-resolved. Restricted
/// execution therefore uses the charge column directly; unrestricted
/// execution converts the scalar columns by full sum/difference before AO
/// lowering.
pub fn gxtb_apply_exchange_sources_to_spin_fock(
    basis: &BasisSet,
    overlap: &Array2<Real>,
    sources: &SourceGeneratorOutput,
    fock: &mut [Array2<Real>],
    nspin: usize,
) -> Result<()> {
    if !(1..=2).contains(&nspin) {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange spin-Fock application needs one or two channels, got {nspin}"
        )));
    }
    let mut converted = sources.clone();
    if nspin == 2 {
        if converted.vsh_exchange.ncols() < 2 {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange spin-Fock conversion needs charge/magnetization columns, got {:?}",
                converted.vsh_exchange.dim()
            )));
        }
        for shell in 0..basis.nsh {
            let charge = sources.vsh_exchange[[shell, 0]];
            let magnetization = sources.vsh_exchange[[shell, 1]];
            converted.vsh_exchange[[shell, 0]] = charge + magnetization;
            converted.vsh_exchange[[shell, 1]] = charge - magnetization;
        }
    }
    gxtb_apply_exchange_sources_to_fock(basis, overlap, &converted, fock, nspin)
}

fn add_mfx_ofx_gradient_sigma_for_input(
    mfx: &MullikenFock,
    ofx: &gxtb::exchange::onsite::Fock,
    input: DenseFockInput<'_>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    mfx_scale: Real,
    ofx_scale: Real,
) -> Result<()> {
    if mfx_scale == 0.0 && ofx_scale == 0.0 {
        return Ok(());
    }

    let nat = input.structure.natoms;
    let nao = input.basis.nao();
    if gradient.dim() != (nat, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX/OFX gradient target has shape {:?}, expected ({nat},3)",
            gradient.dim()
        )));
    }
    if sigma.dim() != (3, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX/OFX sigma target has shape {:?}, expected (3,3)",
            sigma.dim()
        )));
    }
    if input.structure.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "g-xTB MFX/OFX analytical gradients are currently recovered for finite molecules only"
                .to_string(),
        ));
    }
    if input.basis.nsh_at.len() != nat || input.basis.ish_at.len() != nat {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX/OFX structure/basis atom count mismatch: {} atoms, {} shell-count entries, {} shell-offset entries",
            nat,
            input.basis.nsh_at.len(),
            input.basis.ish_at.len()
        )));
    }
    if input.overlap.dim() != (nao, nao)
        || mfx.gamma.dim() != (nao, nao)
        || ofx.lambda().dim() != (nao, nao)
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX/OFX gradient needs overlap/gamma/lambda shapes ({nao},{nao}), got {:?}, {:?}, {:?}",
            input.overlap.dim(),
            mfx.gamma.dim(),
            ofx.lambda().dim()
        )));
    }
    if input.nspin > input.density.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX/OFX gradient requested {} spin channels but only {} density matrices are available",
            input.nspin,
            input.density.len()
        )));
    }
    for spin in 0..input.nspin {
        if input.density[spin].dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX/OFX gradient density channel {spin} has shape {:?}, expected ({nao},{nao})",
                input.density[spin].dim()
            )));
        }
    }

    let gradient_parameters = if mfx_scale == 0.0 {
        gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults()
    } else {
        mfx.gradient_parameters.ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB MFX gradient needs the table-backed SI Eq. 149 kernel parameters"
                    .to_string(),
            )
        })?
    };
    let reference_distances = if mfx_scale == 0.0 {
        Array2::zeros((nat, nat))
    } else {
        gxtb_mfx_reference_distances_from_tables(input.structure)?
    };

    let mut shell_hubbard = vec![0.0; input.basis.nsh];
    let mut average_exponent = vec![0.0; input.basis.nsh];
    if mfx_scale != 0.0 {
        for ish in 0..input.basis.nsh {
            let iat = input.basis.sh2at[ish];
            let local_shell = ish - input.basis.ish_at[iat];
            let atomic_number = input.structure.elements[iat].atomic_number() as usize;
            shell_hubbard[ish] = gxtb_mfx_shell_hardness(atomic_number, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing g-xTB MFX shell hardness for Z={atomic_number}, local shell {local_shell}"
                ))
            })?;
            average_exponent[ish] =
                gxtb_mfx_average_exponent(atomic_number, local_shell).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing g-xTB MFX averaging exponent for Z={atomic_number}, local shell {local_shell}"
                    ))
                })?;
        }
    }

    let zero_lambda_derivative = Array2::zeros((nao, nao));

    for iat in 0..nat {
        for jat in 0..iat {
            let vector = [
                input.structure.positions[iat][0] - input.structure.positions[jat][0],
                input.structure.positions[iat][1] - input.structure.positions[jat][1],
                input.structure.positions[iat][2] - input.structure.positions[jat][2],
            ];
            let r2 = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
            if r2 <= 1.0e-24 {
                continue;
            }
            let distance = r2.sqrt();
            let mut pair_derivative = [0.0; 3];

            for direction in 0..3 {
                let overlap_derivative = fixed_basis_overlap_derivative_pair_matrix(
                    input.basis,
                    iat,
                    jat,
                    r2,
                    &vector,
                    direction,
                )?;
                let gamma_derivative = if mfx_scale == 0.0 {
                    Array2::zeros((nao, nao))
                } else {
                    mfx_gamma_derivative_pair_matrix(
                        input.basis,
                        iat,
                        jat,
                        distance,
                        &vector,
                        direction,
                        reference_distances[[iat, jat]],
                        &shell_hubbard,
                        &average_exponent,
                        gradient_parameters,
                    )?
                };

                let mut directional_derivative = 0.0;
                for spin in 0..input.nspin {
                    let density = input.density[spin].view();

                    if mfx_scale != 0.0 {
                        let mfx_derivative = mfx_fock_matrix_coordinate_derivative(
                            input.overlap.view(),
                            density,
                            mfx.gamma.view(),
                            overlap_derivative.view(),
                            gamma_derivative.view(),
                        )?;
                        directional_derivative += mfx_scale
                            * mfx_energy_from_fock(mfx_derivative.fock_derivative.view(), density)?;
                    }

                    if ofx_scale != 0.0 {
                        let dual_density = ofx_dual_density(input.overlap.view(), density)?;
                        let dual_derivative =
                            ofx_dual_density_derivative(density, overlap_derivative.view())?;
                        directional_derivative += ofx_scale
                            * ofx_energy_directional_derivative(
                                input.basis,
                                dual_density.view(),
                                dual_derivative.view(),
                                ofx.lambda(),
                                zero_lambda_derivative.view(),
                            )?;
                    }
                }

                pair_derivative[direction] = directional_derivative;
                gradient[[iat, direction]] += directional_derivative;
                gradient[[jat, direction]] -= directional_derivative;
            }

            for alpha in 0..3 {
                for beta in 0..3 {
                    sigma[[alpha, beta]] += 0.5
                        * (vector[alpha] * pair_derivative[beta]
                            + pair_derivative[alpha] * vector[beta]);
                }
            }
        }
    }

    Ok(())
}

fn kfock_product_source_directional_derivative_from_parameter_tables(
    basis: &BasisSet,
    source_family: &GxtbKfockProductSources,
    source_family_derivative: &GxtbKfockProductSources,
    parameter_table: &GxtbParameterTable,
    parameter_table_derivative: &GxtbParameterTable,
) -> Result<Array2<Real>> {
    let expected = (basis.nsh, basis.nsh);
    if parameter_table.dim() != expected || parameter_table_derivative.dim() != expected {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock product-source derivative needs parameter tables {:?}, got {:?} and {:?}",
            expected,
            parameter_table.dim(),
            parameter_table_derivative.dim()
        )));
    }
    if source_family.density_overlap_product.dim() != (basis.nao, basis.nao)
        || source_family_derivative.density_overlap_product.dim() != (basis.nao, basis.nao)
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock product-source derivative needs AO source matrices ({},{}), got {:?} and {:?}",
            basis.nao,
            basis.nao,
            source_family.density_overlap_product.dim(),
            source_family_derivative.density_overlap_product.dim()
        )));
    }

    let mut derivative = Array2::<Real>::zeros((basis.nao, basis.nao));
    for col_shell in 0..basis.nsh {
        let col_start = basis.iao_sh[col_shell];
        let col_end = col_start + basis.nao_sh[col_shell];
        for row_shell in 0..basis.nsh {
            let row_start = basis.iao_sh[row_shell];
            let row_end = row_start + basis.nao_sh[row_shell];

            let c_ps = parameter_table.density_overlap_product[[row_shell, col_shell]];
            let c_sps =
                parameter_table.half_overlap_density_overlap_product[[row_shell, col_shell]];
            let c_p = parameter_table.density[[row_shell, col_shell]];
            let dc_ps = parameter_table_derivative.density_overlap_product[[row_shell, col_shell]];
            let dc_sps = parameter_table_derivative.half_overlap_density_overlap_product
                [[row_shell, col_shell]];
            let dc_p = parameter_table_derivative.density[[row_shell, col_shell]];

            for coeff in [c_ps, c_sps, c_p, dc_ps, dc_sps, dc_p] {
                if !coeff.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB recovered get_kfock product-source derivative coefficient ({row_shell},{col_shell}) is invalid: {coeff}"
                    )));
                }
            }

            for mu in row_start..row_end {
                for nu in col_start..col_end {
                    derivative[[mu, nu]] = dc_ps * source_family.density_overlap_product[[mu, nu]]
                        + c_ps * source_family_derivative.density_overlap_product[[mu, nu]]
                        + dc_sps * source_family.half_overlap_density_overlap_product[[mu, nu]]
                        + c_sps
                            * source_family_derivative.half_overlap_density_overlap_product
                                [[mu, nu]]
                        + dc_p * source_family.density[[mu, nu]]
                        + c_p * source_family_derivative.density[[mu, nu]];
                }
            }
        }
    }

    Ok(derivative)
}

fn active_atom_ao_range(basis: &BasisSet, atom: usize) -> Result<(usize, usize)> {
    if atom >= basis.nsh_at.len() || basis.nsh_at[atom] == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB active derivative atom {atom} has no basis shells"
        )));
    }
    let first_shell = basis.ish_at[atom];
    let last_shell = first_shell + basis.nsh_at[atom] - 1;
    let start = basis.iao_sh[first_shell];
    let end = basis.iao_sh[last_shell] + basis.nao_sh[last_shell];
    Ok((start, end))
}

/// Multiply a geometric source from the left while using its exact atomic
/// support: outside the active atom's AO rows, only active-atom columns can be
/// nonzero. This is the block form of the same dense product.
fn active_atom_source_left_dot(
    source: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
    active_ao_range: Option<(usize, usize)>,
) -> Result<Array2<Real>> {
    if source.nrows() != source.ncols() || source.ncols() != rhs.nrows() {
        return Err(Error::InvalidInput(format!(
            "g-xTB active-source left product shape mismatch: {:?} dot {:?}",
            source.dim(),
            rhs.dim()
        )));
    }
    let Some((start, end)) = active_ao_range else {
        return Ok(source.dot(&rhs));
    };
    let n = source.nrows();
    if start >= end || end > n {
        return Err(Error::InvalidInput(format!(
            "g-xTB active-source AO range {start}..{end} is invalid for {n} AOs"
        )));
    }
    let mut product = Array2::<Real>::zeros((n, rhs.ncols()));
    product
        .slice_mut(s![start..end, ..])
        .assign(&source.slice(s![start..end, ..]).dot(&rhs));
    if start != 0 {
        product.slice_mut(s![..start, ..]).assign(
            &source
                .slice(s![..start, start..end])
                .dot(&rhs.slice(s![start..end, ..])),
        );
    }
    if end != n {
        product.slice_mut(s![end.., ..]).assign(
            &source
                .slice(s![end.., start..end])
                .dot(&rhs.slice(s![start..end, ..])),
        );
    }
    Ok(product)
}

/// Right-product counterpart of `active_atom_source_left_dot`.
fn active_atom_source_right_dot(
    lhs: ArrayView2<'_, Real>,
    source: ArrayView2<'_, Real>,
    active_ao_range: Option<(usize, usize)>,
) -> Result<Array2<Real>> {
    if source.nrows() != source.ncols() || lhs.ncols() != source.nrows() {
        return Err(Error::InvalidInput(format!(
            "g-xTB active-source right product shape mismatch: {:?} dot {:?}",
            lhs.dim(),
            source.dim()
        )));
    }
    let Some((start, end)) = active_ao_range else {
        return Ok(lhs.dot(&source));
    };
    let n = source.nrows();
    if start >= end || end > n {
        return Err(Error::InvalidInput(format!(
            "g-xTB active-source AO range {start}..{end} is invalid for {n} AOs"
        )));
    }
    let mut product = Array2::<Real>::zeros((lhs.nrows(), n));
    product
        .slice_mut(s![.., start..end])
        .assign(&lhs.dot(&source.slice(s![.., start..end])));
    if start != 0 {
        product.slice_mut(s![.., ..start]).assign(
            &lhs.slice(s![.., start..end])
                .dot(&source.slice(s![start..end, ..start])),
        );
    }
    if end != n {
        product.slice_mut(s![.., end..]).assign(
            &lhs.slice(s![.., start..end])
                .dot(&source.slice(s![start..end, end..])),
        );
    }
    Ok(product)
}

fn kfock_source_stage_overlap_derivative(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap: ArrayView2<'_, Real>,
    density_overlap_derivative: Array2<Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
    one_based_column: usize,
) -> Result<GxtbKfockSourceStage> {
    let density_overlap_product_derivative =
        &(&density_overlap_derivative * &overlap) + &(&density_overlap * &overlap_derivative);

    let onsite_fx_inputs = GxtbKfockOnsiteFxInputVectors {
        density_column_source: Array1::zeros(basis.nao),
        density_overlap_diagonal_source: gxtb_get_kfock_density_overlap_diagonal_source(
            density_overlap_derivative.view(),
        )?,
        product_row_sum_source: gxtb_get_kfock_product_row_sum_source(
            density_overlap_product_derivative.view(),
        )?,
    };
    let onsite_fx_vectors = gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter_all_atoms(
        &onsite_fx_inputs,
        basis,
        onecenter_shell_tensor,
    )?;

    Ok(GxtbKfockSourceStage {
        source_column_count: density.ncols(),
        one_based_column,
        density_overlap_workspace: density_overlap_derivative,
        density_overlap_product: density_overlap_product_derivative,
        onsite_fx_inputs,
        onsite_fx_vectors,
    })
}

fn gxtb_kfock_general_source_family_overlap_derivative(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
) -> Result<GxtbKfockProductSources> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB recovered get_kfock source-family derivative",
        density,
        overlap,
    )?;
    if overlap_derivative.dim() != (basis.nao, basis.nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock source-family derivative needs dS shape ({},{}), got {:?}",
            basis.nao,
            basis.nao,
            overlap_derivative.dim()
        )));
    }

    let density_overlap_product = density.dot(&overlap_derivative);
    let overlap_density_product = overlap.dot(&density);
    let overlap_density_product_derivative = overlap_derivative.dot(&density);
    let half_overlap_density_overlap_product = (&overlap_density_product_derivative.dot(&overlap)
        + &overlap_density_product.dot(&overlap_derivative))
        * 0.5;

    Ok(GxtbKfockProductSources {
        density_overlap_product,
        half_overlap_density_overlap_product,
        density: Array2::<Real>::zeros((basis.nao, basis.nao)),
    })
}

fn zero_gxtb_parameter_table(basis: &BasisSet) -> GxtbParameterTable {
    GxtbParameterTable {
        density_overlap_product: Array2::<Real>::zeros((basis.nsh, basis.nsh)),
        half_overlap_density_overlap_product: Array2::<Real>::zeros((basis.nsh, basis.nsh)),
        density: Array2::<Real>::zeros((basis.nsh, basis.nsh)),
        max_abs_fit_residual: 0.0,
        max_abs_fit_residual_row: 0,
        max_abs_fit_residual_col: 0,
    }
}

pub(crate) fn gxtb_kfock_charge_shell_overlap_directional_derivative(
    input: DenseFockInput<'_>,
    overlap_derivative: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    let nao = input.basis.nao();
    if overlap_derivative.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB live-qsh overlap derivative needs dS shape ({nao},{nao}), got {:?}",
            overlap_derivative.dim()
        )));
    }
    if input.density.len() < input.nspin {
        return Err(Error::InvalidInput(format!(
            "g-xTB live-qsh overlap derivative needs {} density channels, got {}",
            input.nspin,
            input.density.len()
        )));
    }

    let mut derivative = Array1::<Real>::zeros(input.basis.nsh);
    for ao in 0..nao {
        let shell = input.basis.ao2sh[ao];
        for nu in 0..nao {
            let charge_density = input
                .density
                .iter()
                .take(input.nspin)
                .map(|density| density[[ao, nu]])
                .sum::<Real>();
            derivative[shell] -= charge_density * overlap_derivative[[nu, ao]];
        }
    }
    Ok(derivative)
}

fn gxtb_get_gons_live_cache_directional_derivatives_from_fields(
    basis: &BasisSet,
    fields: &GxtbOnsiteExchangeCache,
    shell_charge_derivative: ArrayView1<'_, Real>,
) -> Result<(Array3<Real>, Array2<Real>)> {
    #[cfg(feature = "gxtb-audit")]
    note_gxtb_kfock_live_cache_directional_build();
    if shell_charge_derivative.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons live derivative needs {} shell-charge derivatives, got {}",
            basis.nsh,
            shell_charge_derivative.len()
        )));
    }
    let (max_local, _, nat) = fields.charge_scaled_lambda.dim();
    let mut lambda_cache_derivative = Array3::<Real>::zeros((max_local, max_local, nat));
    let mut rotational_cache_derivative = Array2::<Real>::zeros((max_local, nat));

    for atom in 0..nat {
        let shell_start = basis.ish_at[atom];
        let shell_end = shell_start + basis.nsh_at[atom];
        for local_target in 0..basis.nsh_at[atom] {
            for local_source in 0..basis.nsh_at[atom] {
                let mut value = 0.0;
                for shell in shell_start..shell_end {
                    value += fields.lambda_charge_derivative[[local_target, local_source, shell]]
                        * shell_charge_derivative[shell];
                }
                lambda_cache_derivative[[local_target, local_source, atom]] = value;
            }
            let mut rotational = 0.0;
            for shell in shell_start..shell_end {
                rotational += fields.rotational_same_shell_charge_derivative[[local_target, shell]]
                    * shell_charge_derivative[shell];
            }
            rotational_cache_derivative[[local_target, atom]] = rotational;
        }
    }

    Ok((lambda_cache_derivative, rotational_cache_derivative))
}

struct GxtbKfockLiveCacheDirectionalDerivatives {
    lambda_cache: Array3<Real>,
    rotational_shell_scales: Array1<Real>,
}

fn prepare_gxtb_kfock_live_cache_directional_derivatives(
    basis: &BasisSet,
    fields: &GxtbOnsiteExchangeCache,
    shell_charge_derivative: ArrayView1<'_, Real>,
) -> Result<GxtbKfockLiveCacheDirectionalDerivatives> {
    let (lambda_cache, rotational_cache) =
        gxtb_get_gons_live_cache_directional_derivatives_from_fields(
            basis,
            fields,
            shell_charge_derivative,
        )?;
    let rotational_shell_scales =
        gxtb_onsite_rotational_shell_scales(basis, rotational_cache.view())?;
    Ok(GxtbKfockLiveCacheDirectionalDerivatives {
        lambda_cache,
        rotational_shell_scales,
    })
}

fn gxtb_kfock_invariant_product_source_directional_derivative(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    density_derivative: Option<ArrayView2<'_, Real>>,
    parameter_table: &GxtbParameterTable,
    gamma_derivative: ArrayView2<'_, Real>,
    fields: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
    cache_derivatives: Option<&GxtbKfockLiveCacheDirectionalDerivatives>,
) -> Result<Array2<Real>> {
    let mut derivative = Array2::<Real>::zeros((basis.nao, basis.nao));
    if let Some(density_derivative) = density_derivative {
        gxtb_shell_hadamard_add(
            &mut derivative,
            density_derivative,
            basis,
            parameter_table.density.view(),
            1.0,
        )?;
    }
    gxtb_shell_hadamard_add(
        &mut derivative,
        density,
        basis,
        gamma_derivative,
        1.0,
    )?;
    if let Some(density_derivative) = density_derivative {
        gxtb_onsite_fx_onecenter_tensor_hadamard_add(
            &mut derivative,
            density_derivative,
            basis,
            fields.charge_scaled_lambda.view(),
            0.5,
        )?;
        gxtb_onsite_ri_hadamard_add(
            &mut derivative,
            density_derivative,
            basis,
            rotational_shell_scales.as_slice().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB invariant derivative cache290 scales must be contiguous".to_string(),
                )
            })?,
            -2.0,
        )?;
    }
    if let Some(cache_derivatives) = cache_derivatives {
        gxtb_onsite_fx_onecenter_tensor_hadamard_add(
            &mut derivative,
            density,
            basis,
            cache_derivatives.lambda_cache.view(),
            0.5,
        )?;
        gxtb_onsite_ri_hadamard_add(
            &mut derivative,
            density,
            basis,
            cache_derivatives
                .rotational_shell_scales
                .as_slice()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB invariant derivative dcache290 scales must be contiguous"
                            .to_string(),
                    )
                })?,
            -2.0,
        )?;
    }
    Ok(derivative)
}

fn gxtb_kfock_overlap_density_source_directional_derivative(
    basis: &BasisSet,
    overlap_density: ArrayView2<'_, Real>,
    density_overlap: ArrayView2<'_, Real>,
    overlap_density_derivative: ArrayView2<'_, Real>,
    density_overlap_derivative: ArrayView2<'_, Real>,
    atom_bond_order_damping_derivative: ArrayView2<'_, Real>,
    parameter_table: &GxtbParameterTable,
    gamma_derivative: ArrayView2<'_, Real>,
    local_correction_scale_fields: &GxtbKfockLocalCorrectionScales,
    fields: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
    cache_derivatives: Option<&GxtbKfockLiveCacheDirectionalDerivatives>,
) -> Result<Array2<Real>> {
    let mut derivative = Array2::<Real>::zeros((basis.nao, basis.nao));

    gxtb_shell_hadamard_add(
        &mut derivative,
        overlap_density_derivative,
        basis,
        parameter_table.density.view(),
        1.0,
    )?;
    gxtb_shell_hadamard_add(
        &mut derivative,
        overlap_density.view(),
        basis,
        gamma_derivative,
        1.0,
    )?;
    gxtb_atom_hadamard_add(
        &mut derivative,
        overlap_density_derivative,
        basis,
        local_correction_scale_fields
            .atom_bond_order_damping_matrix
            .view(),
        -4.0,
    )?;
    gxtb_atom_hadamard_add(
        &mut derivative,
        overlap_density.view(),
        basis,
        atom_bond_order_damping_derivative,
        -4.0,
    )?;
    gxtb_onsite_fx_onecenter_tensor_hadamard_add(
        &mut derivative,
        density_overlap_derivative,
        basis,
        fields.charge_scaled_lambda.view(),
        0.5,
    )?;
    gxtb_onsite_ri_hadamard_add(
        &mut derivative,
        overlap_density_derivative,
        basis,
        rotational_shell_scales.as_slice().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB cluster1 derivative cache290 scales must be contiguous".to_string(),
            )
        })?,
        -2.0,
    )?;
    if let Some(cache_derivatives) = cache_derivatives {
        gxtb_onsite_fx_onecenter_tensor_hadamard_add(
            &mut derivative,
            density_overlap,
            basis,
            cache_derivatives.lambda_cache.view(),
            0.5,
        )?;
        gxtb_onsite_ri_hadamard_add(
            &mut derivative,
            overlap_density,
            basis,
            cache_derivatives
                .rotational_shell_scales
                .as_slice()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB cluster1 derivative dcache290 scales must be contiguous".to_string(),
                    )
                })?,
            -2.0,
        )?;
    }
    Ok(derivative)
}

struct KfockCartesianProducts<'a> {
    atom: usize,
    metric: &'a MetricProductSupport,
    overlap: Option<&'a MetricProductSupport>,
    shell_charge: ArrayView1<'a, Real>,
    shell_handoff: &'a mut Array1<Real>,
}

struct KfockDirectionalReference<'a> {
    ps: ArrayView2<'a, Real>,
    sp: ArrayView2<'a, Real>,
    half_sps: ArrayView2<'a, Real>,
    invariant: ArrayView2<'a, Real>,
    accumulator: ArrayView2<'a, Real>,
    onsite_inputs: &'a GxtbKfockOnsiteFxInputVectors,
    onsite_density_column: ArrayView1<'a, Real>,
    onsite_ps_diagonal: ArrayView1<'a, Real>,
    one_based_column: usize,
    parameter_table: &'a GxtbParameterTable,
    local: &'a GxtbKfockLocalCorrectionScales,
    fields: Option<&'a GxtbOnsiteExchangeCache>,
    rotational: Option<ArrayView1<'a, Real>>,
}

impl<'a> From<&'a GxtbKfockDensityEvaluation> for KfockDirectionalReference<'a> {
    fn from(evaluation: &'a GxtbKfockDensityEvaluation) -> Self {
        let families = &evaluation.onsite_ri_bo_sources.source_families;
        let stage = &evaluation.source_stage;
        Self {
            ps: stage.density_overlap_workspace.view(),
            sp: families.overlap_density_source.view(),
            half_sps: families.half_overlap_density_overlap_source.view(),
            invariant: evaluation.dense_exchange_product_source.view(),
            accumulator: evaluation.source_accumulator_before_final_overlap.view(),
            onsite_inputs: &stage.onsite_fx_inputs,
            onsite_density_column: stage.onsite_fx_vectors.onsite_fx_density_column.view(),
            onsite_ps_diagonal: stage.onsite_fx_vectors.onsite_fx_density_overlap_diagonal.view(),
            one_based_column: stage.one_based_column,
            parameter_table: &evaluation.parameter_table,
            local: &evaluation.onsite_ri_bo_sources.local_correction_scales,
            fields: evaluation.live_cache_fields.as_ref(),
            rotational: evaluation.live_rotational_shell_scales.as_ref().map(|scales| scales.view()),
        }
    }
}

enum KfockGammaDerivative<'a> {
    Ao(ArrayView2<'a, Real>),
    Shell(ArrayView2<'a, Real>),
}

pub(crate) fn live_qsh_kfock_directional_fock_derivative(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    density: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    gamma_derivative: ArrayView2<'_, Real>,
    atom_bond_order_damping_derivative: ArrayView2<'_, Real>,
    differentiate_live_shell_charges: bool,
    active_ao_range: Option<(usize, usize)>,
    prepared_density_evaluation: Option<&GxtbKfockDensityEvaluation>,
) -> Result<Array2<Real>> {
    let owned;
    let evaluation = if let Some(evaluation) = prepared_density_evaluation {
        evaluation
    } else {
        owned = kfock.evaluate_density_with_nspin(
            input.structure, input.basis, input.overlap.view(), density, input.nspin,
        )?;
        &owned
    };
    live_qsh_kfock_directional_fock_products(
        kfock, input, density, overlap_derivative, KfockGammaDerivative::Ao(gamma_derivative),
        atom_bond_order_damping_derivative, differentiate_live_shell_charges,
        active_ao_range, KfockDirectionalReference::from(evaluation), None,
    )
}

fn live_qsh_kfock_directional_fock_products(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    density: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    gamma_derivative: KfockGammaDerivative<'_>,
    atom_bond_order_damping_derivative: ArrayView2<'_, Real>,
    differentiate_live_shell_charges: bool,
    active_ao_range: Option<(usize, usize)>,
    density_evaluation: KfockDirectionalReference<'_>,
    mut cartesian: Option<KfockCartesianProducts<'_>>,
) -> Result<Array2<Real>> {
    #[cfg(feature = "gxtb-audit")]
    note_gxtb_kfock_directional_fock_replay();
    let shell_charges = kfock.live_shell_charges.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "g-xTB live-qsh KFOCK derivative requires accepted charge shell charges".to_string(),
        )
    })?;
    let owned_fields;
    let fields = if let Some(fields) = density_evaluation.fields {
        fields
    } else {
        owned_fields = gxtb_onsite_exchange_cache_from_shell_charges(
            input.structure,
            input.basis,
            shell_charges.view(),
        )?;
        &owned_fields
    };
    let cache_derivatives = if differentiate_live_shell_charges {
        let charge;
        let shell_charge_derivative = if let Some(cartesian) = &cartesian {
            cartesian.shell_charge
        } else {
            charge = gxtb_kfock_charge_shell_overlap_directional_derivative(input, overlap_derivative)?;
            charge.view()
        };
        Some(prepare_gxtb_kfock_live_cache_directional_derivatives(
            input.basis, fields, shell_charge_derivative,
        )?)
    } else {
        None
    };
    let owned_rotational_shell_scales;
    let rotational_shell_scales =
        if let Some(scales) = density_evaluation.rotational {
            scales
        } else {
            owned_rotational_shell_scales = gxtb_onsite_rotational_shell_scales(
                input.basis,
                fields.rotational_same_shell_scale.view(),
            )?;
            owned_rotational_shell_scales.view()
        };

    let parameter_table_derivative;
    let gamma_shell = match gamma_derivative {
        KfockGammaDerivative::Ao(gamma) => {
            #[cfg(feature = "gxtb-audit")]
            note_gxtb_kfock_directional_parameter_table_build();
            parameter_table_derivative = gxtb_kfock_parameter_table_from_ao_gamma(input.basis, gamma)?;
            parameter_table_derivative.density.view()
        }
        KfockGammaDerivative::Shell(gamma) => gamma,
    };
    let metric = cartesian.as_ref().map(|cartesian| cartesian.metric);
    let reference_overlap = cartesian.as_ref().and_then(|cartesian| cartesian.overlap);
    let right_sx = |matrix| match metric {
        Some(metric) => metric.right_product(matrix, overlap_derivative),
        None => active_atom_source_right_dot(matrix, overlap_derivative, active_ao_range),
    };
    let left_sx = |matrix| match metric {
        Some(metric) => metric.left_product(overlap_derivative, matrix),
        None => active_atom_source_left_dot(overlap_derivative, matrix, active_ao_range),
    };
    let right_s = |matrix| match reference_overlap {
        Some(support) => support.right_product(matrix, input.overlap.view()),
        None => algebra::blas::gemm_views(matrix, input.overlap.view())
            .map_err(|error| Error::Linalg(error.to_string())),
    };
    let density_overlap_derivative = right_sx(density)?;
    let overlap_density_derivative = if metric.is_some() {
        density_overlap_derivative.t().to_owned()
    } else {
        left_sx(density)?
    };

    let mut source_stage_derivative = kfock_source_stage_overlap_derivative(
        input.basis,
        density,
        input.overlap.view(),
        density_evaluation.ps,
        density_overlap_derivative,
        overlap_derivative,
        fields.charge_scaled_lambda.view(),
        density_evaluation.one_based_column,
    )?;
    if let Some(cache_derivatives) = cache_derivatives.as_ref() {
        let tensor_source_vectors = gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter_all_atoms(
            density_evaluation.onsite_inputs,
            input.basis,
            cache_derivatives.lambda_cache.view(),
        )?;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_column += &tensor_source_vectors.onsite_fx_density_column;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal +=
            &tensor_source_vectors.onsite_fx_density_overlap_diagonal;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_product_row_sum += &tensor_source_vectors.onsite_fx_product_row_sum;
    }

    let product_source_derivative = gxtb_kfock_invariant_product_source_directional_derivative(
        input.basis,
        density,
        None,
        density_evaluation.parameter_table,
        gamma_shell,
        fields,
        rotational_shell_scales,
        cache_derivatives.as_ref(),
    )?;

    let overlap_density = density_evaluation.sp;
    let overlap_density_term_derivative = gxtb_kfock_overlap_density_source_directional_derivative(
        input.basis,
        overlap_density,
        overlap_density.t(),
        overlap_density_derivative.view(),
        source_stage_derivative.density_overlap_workspace.view(),
        atom_bond_order_damping_derivative,
        density_evaluation.parameter_table,
        gamma_shell,
        density_evaluation.local,
        fields,
        rotational_shell_scales,
        cache_derivatives.as_ref(),
    )?;

    let sandwiched_density_source = density_evaluation.half_sps;
    let sandwiched_density_source_derivative = if metric.is_some() {
        let left = right_s(overlap_density_derivative.view())?;
        (&left + &left.t()) * 0.5
    } else {
        (left_sx(density_evaluation.ps)?
            + right_sx(overlap_density)?) * 0.5
    };
    if let Some(cartesian) = cartesian.as_mut() {
        let handoff = super::kernel::handoff::kfock_shell_potential_overlap_tangent(
            input.basis, density, overlap_density, sandwiched_density_source,
            overlap_density_derivative.view(), sandwiched_density_source_derivative.view(),
            fields, gxtb_get_kfock_spin_scale(input.nspin)?,
        )?;
        // The same SP and SPS tangents supply the scalar handoff.
        *cartesian.shell_handoff += &handoff;
    }
    let sandwiched_density_term_derivative =
        gxtb_kfock_invariant_product_source_directional_derivative(
            input.basis,
            sandwiched_density_source,
            Some(sandwiched_density_source_derivative.view()),
        density_evaluation.parameter_table,
            gamma_shell,
            fields,
            rotational_shell_scales,
            cache_derivatives.as_ref(),
        )?;

    let source_accumulator = density_evaluation.accumulator;

    let mut source_accumulator_derivative = overlap_density_term_derivative;
    gxtb_kfock_add_symmetric_onsite_source(
        &mut source_accumulator_derivative,
        overlap_derivative,
        density_evaluation.onsite_density_column,
    )?;
    gxtb_kfock_add_symmetric_onsite_source(
        &mut source_accumulator_derivative,
        input.overlap.view(),
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
    )?;
    let left_product = left_sx(density_evaluation.invariant)?;
    source_accumulator_derivative.scaled_add(0.5, &left_product);
    if let Some(cartesian) = cartesian {
        let mut product = Array2::zeros(input.overlap.dim());
        curvature::add_radial_source_product(
            input.basis, cartesian.atom, input.overlap.view(),
            product_source_derivative.view(), &mut product,
        )?;
        source_accumulator_derivative.scaled_add(0.5, &product);
    } else {
        let product = active_atom_source_right_dot(
            input.overlap.view(), product_source_derivative.view(), active_ao_range,
        )?;
        source_accumulator_derivative.scaled_add(0.5, &product);
    }

    let mut loop_entry_derivative = sandwiched_density_term_derivative
        + right_s(source_accumulator_derivative.view())?
        + right_sx(source_accumulator)?;
    gxtb_kfock_add_row_scaled_overlap(
        &mut loop_entry_derivative, input.overlap.view(),
        source_stage_derivative.onsite_fx_vectors.onsite_fx_density_overlap_diagonal.view(), 0.5,
    )?;

    let scatter_indices = gxtb_kfock_default_ao_cache_scatter_indices(input.basis.nao)?;
    let derivative = gxtb_kfock_assemble_cache_sym(
        loop_entry_derivative.view(),
        overlap_derivative,
        density_evaluation.onsite_ps_diagonal,
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        &scatter_indices,
        gxtb_get_kfock_spin_scale(input.nspin)?,
    )?;
    Ok(derivative.final_cache)
}

#[cfg(all(test, feature = "gxtb-audit"))]
pub(crate) fn combined_exchange_directional_fock_derivative(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    density: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    gamma_derivative: ArrayView2<'_, Real>,
    atom_bond_order_damping_derivative: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    kfock_hadamard_directional_fock_derivative_with_prepared_evaluation(
        kfock,
        input,
        density,
        overlap_derivative,
        gamma_derivative,
        atom_bond_order_damping_derivative,
        None,
    )
}

fn kfock_hadamard_directional_fock_derivative_with_prepared_evaluation(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    density: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    gamma_derivative: ArrayView2<'_, Real>,
    atom_bond_order_damping_derivative: ArrayView2<'_, Real>,
    prepared_density_evaluation: Option<&GxtbKfockDensityEvaluation>,
) -> Result<Array2<Real>> {
    if kfock.live_shell_charges.is_some() {
        return live_qsh_kfock_directional_fock_derivative(
            kfock,
            input,
            density,
            overlap_derivative,
            gamma_derivative,
            atom_bond_order_damping_derivative,
            true,
            None,
            prepared_density_evaluation,
        );
    }
    let owned_density_evaluation;
    let density_evaluation = if let Some(density_evaluation) = prepared_density_evaluation {
        density_evaluation
    } else {
        owned_density_evaluation = kfock.evaluate_density_with_nspin(
            input.structure,
            input.basis,
            input.overlap.view(),
            density,
            input.nspin,
        )?;
        &owned_density_evaluation
    };
    let source_family_derivative = gxtb_kfock_general_source_family_overlap_derivative(
        input.basis,
        density,
        input.overlap.view(),
        overlap_derivative,
    )?;
    let dynamic_onecenter_shell_tensor = if kfock.onecenter_shell_tensor_source
        == GxtbKfockOnecenterSource::DualDensityChargeWindow
    {
        Some(gxtb_kfock_charge_scaled_onecenter_tensor_from_dual_density(
            input.structure,
            input.basis,
            input.overlap.view(),
            density,
        )?)
    } else {
        None
    };
    let live_onecenter_shell_tensor = dynamic_onecenter_shell_tensor
        .as_ref()
        .map(|tensor| tensor.view())
        .unwrap_or_else(|| kfock.onecenter_shell_tensor.view());
    let density_overlap_derivative = density.dot(&overlap_derivative);
    let mut source_stage_derivative = kfock_source_stage_overlap_derivative(
        input.basis,
        density,
        input.overlap.view(),
        density_evaluation
            .source_stage
            .density_overlap_workspace
            .view(),
        density_overlap_derivative,
        overlap_derivative,
        live_onecenter_shell_tensor,
        density_evaluation.source_stage.one_based_column,
    )?;

    // The released Eq.156 owner rebuilds the one-center get_gons tensor from
    // the dual density for every density/overlap state.  Its overlap
    // differential is therefore an additional source-stage term:
    //
    //   d(Lambda x) = Lambda dx + dLambda x.
    //
    // `kfock_source_stage_overlap_derivative` supplies the first
    // term.  The block below supplies the second through the already recovered
    // Eq.156 source-window and Eq.155 get_gons derivatives.
    if kfock.onecenter_shell_tensor_source == GxtbKfockOnecenterSource::DualDensityChargeWindow {
        let source_window_derivative =
            gxtb_ofx_dual_density_charge_source_window_overlap_derivative(
                input.basis,
                input.overlap.view(),
                density,
                overlap_derivative,
            )?;
        let onecenter_tensor_derivative =
            gxtb_onsite_source_tensor_derivative_from_charge_window_derivative(
                input.structure,
                input.basis,
                source_window_derivative
                    .shell_pair_charge_window_derivative
                    .view(),
            )?
            .source_charge_scaled_lambda_derivative;
        let tensor_source_vectors = gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter_all_atoms(
            &density_evaluation.source_stage.onsite_fx_inputs,
            input.basis,
            onecenter_tensor_derivative.view(),
        )?;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_column += &tensor_source_vectors.onsite_fx_density_column;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal +=
            &tensor_source_vectors.onsite_fx_density_overlap_diagonal;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_product_row_sum += &tensor_source_vectors.onsite_fx_product_row_sum;
    }

    let parameter_table = if let Some(parameter_table) = kfock.parameter_table() {
        parameter_table.clone()
    } else {
        gxtb_kfock_default_parameter_table(input.structure, input.basis)?
    };
    let parameter_table_derivative = if kfock.parameter_table().is_some() {
        gxtb_kfock_parameter_table_from_ao_gamma(input.basis, gamma_derivative)?
    } else {
        zero_gxtb_parameter_table(input.basis)
    };

    let product_source_derivative =
        kfock_product_source_directional_derivative_from_parameter_tables(
            input.basis,
            &density_evaluation.source_producer_source_family,
            &source_family_derivative,
            &parameter_table,
            &parameter_table_derivative,
        )?;

    let left = overlap_derivative
        .dot(&density_evaluation.dense_exchange_product_source)
        .dot(input.overlap);
    let middle = input
        .overlap
        .dot(&product_source_derivative)
        .dot(input.overlap);
    let right = input
        .overlap
        .dot(&density_evaluation.dense_exchange_product_source)
        .dot(&overlap_derivative);
    let mut derivative = left + middle + right;

    for row in 0..input.basis.nao {
        let scale = density_evaluation
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal[row];
        let scale_derivative = source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal[row];
        if !scale.is_finite() || !scale_derivative.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock late row scale derivative at row {row} is invalid: scale={scale}, dscale={scale_derivative}"
            )));
        }
        for col in 0..input.basis.nao {
            derivative[[row, col]] += 0.5
                * (scale_derivative * input.overlap[[row, col]]
                    + scale * overlap_derivative[[row, col]]);
        }
    }

    let scatter_indices = gxtb_kfock_default_ao_cache_scatter_indices(input.basis.nao)?;
    {
        let target_len = derivative.len();
        let target_slice = derivative.as_slice_memory_order_mut().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB recovered get_kfock derivative target must be contiguous".to_string(),
            )
        })?;
        let scatter_target =
            ArrayViewMut1::from_shape((target_len,), target_slice).map_err(|err| {
                Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock derivative scatter target view failed: {err}"
                ))
            })?;
        gxtb_kfock_add_diagonal_scatter(
            scatter_target,
            source_stage_derivative
                .onsite_fx_vectors
                .onsite_fx_product_row_sum
                .view(),
            &scatter_indices,
        )?;
    }

    apply_post_cluster_symmetric_update(
        derivative.view_mut(),
        gxtb_get_kfock_spin_scale(input.nspin)?,
    )?;
    Ok(derivative)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GxtbKfockDerivativeChannel {
    All,
    ExplicitMullikenBocorr,
    OverlapHandoff,
}

/// Build the matrix-valued AO destination returned by released `get_kgrad`.
///
/// Dynamic captures at the three x86 DSYMM calls prove the following ordered
/// contract for each spin density `P`: the first call forms `S*P`; the two
/// derivative calls retain their existing Hadamard/DAXPY destinations with
/// `beta=1`; and the caller receives `spin_scale/4 * (C + C^T)`. The normal
/// driver preserves this matrix when `get_wdensity` performs its orbital
/// DGEMM with `beta=1`, so H0 consumes the complete exchange handoff.
fn kfock_density_evaluations_for_input(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
) -> Result<Vec<GxtbKfockDensityEvaluation>> {
    input
        .density
        .iter()
        .take(input.nspin)
        .map(|density| {
            kfock.evaluate_density_with_nspin(
                input.structure,
                input.basis,
                input.overlap.view(),
                density.view(),
                input.nspin,
            )
        })
        .collect()
}

/// Minimal final-gradient state for one released KFOCK density channel.
///
/// The inspectable replay retains every captured intermediate, including the
/// final Fock cache.  The reverse gradient consumes only the canonical
/// `P*S`, `S*P`, `0.5*S*P*S`, cluster-1, and cluster-3 sources plus two
/// onsite column scales.  Keeping exactly those objects avoids replaying the
/// forward final-cache lowering solely to differentiate its scalar result.
/// This is an algebraic projection of the retained replay, not a separate
/// theory path; runtime equality is pinned against that replay by
/// `finite_runtime_exchange_split_matches_required_diagnostic_destinations`.
#[derive(Debug)]
struct GxtbKfockGradientIntermediates {
    exact_blocks: Arc<GxtbExactAoBlocks>,
    density_overlap: Array2<Real>,
    half_overlap_density_overlap: Array2<Real>,
    overlap_density_hadamard_source: Array2<Real>,
    density_hadamard_source: Array2<Real>,
    onsite_fx_density_column: Array1<Real>,
    onsite_fx_density_overlap_diagonal: Array1<Real>,
}

impl GxtbKfockGradientIntermediates {
    fn overlap_density(&self) -> ArrayView2<'_, Real> {
        self.density_overlap.t()
    }

    fn products(&self) -> KfockSpinProducts<'_> {
        KfockSpinProducts {
            exact_blocks: &self.exact_blocks,
            density_overlap: self.density_overlap.view(),
            half_overlap_density_overlap: self.half_overlap_density_overlap.view(),
            onsite_fx_density_column: self.onsite_fx_density_column.view(),
            onsite_fx_density_overlap_diagonal: self.onsite_fx_density_overlap_diagonal.view(),
        }
    }

    /// The cluster-1 source plus `S*X`, the first handoff destination.
    fn first_product(&self, overlap: ArrayView2<'_, Real>) -> Result<Array2<Real>> {
        let mut first = self.overlap_density_hadamard_source.clone();
        self.exact_blocks.add_scaled_product(
            &mut first,
            overlap,
            self.density_hadamard_source.view(),
            1.0,
        )?;
        Ok(first)
    }
}

/// Final-density products of one spin channel that the exchange nuclear
/// gradient contracts, borrowed from the SCF energy evaluation or from a
/// gradient-side rebuild.
struct KfockSpinProducts<'a> {
    exact_blocks: &'a GxtbExactAoBlocks,
    density_overlap: ArrayView2<'a, Real>,
    half_overlap_density_overlap: ArrayView2<'a, Real>,
    onsite_fx_density_column: ArrayView1<'a, Real>,
    onsite_fx_density_overlap_diagonal: ArrayView1<'a, Real>,
}

impl<'a> KfockSpinProducts<'a> {
    fn retained(exact_blocks: &'a GxtbExactAoBlocks, products: &'a KfockGradientProducts) -> Self {
        Self {
            exact_blocks,
            density_overlap: products.density_overlap.view(),
            half_overlap_density_overlap: products.half_overlap_density_overlap.view(),
            onsite_fx_density_column: products.onsite_fx_density_column.view(),
            onsite_fx_density_overlap_diagonal: products.onsite_fx_density_overlap_diagonal.view(),
        }
    }
}

fn kfock_onsite_overlap_column(
    basis: &BasisSet,
    source: ArrayView2<'_, Real>,
    lambda: ArrayView3<'_, Real>,
) -> Result<Array1<Real>> {
    let source = gxtb_get_kfock_density_overlap_diagonal_source(source)?;
    let mut column = Array1::zeros(basis.nao);
    gxtb_onsite_fx_onecenter_shell_tensor_symv(
        column.as_slice_mut().expect("owned column is contiguous"),
        source.as_slice().expect("owned diagonal is contiguous"),
        basis,
        lambda,
    )?;
    Ok(column)
}

fn kfock_gradient_intermediates_for_input(
    kfock: &mut GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
) -> Result<Vec<GxtbKfockGradientIntermediates>> {
    // These gradient contractions own their established block products. Retain
    // the joint AO partition without constructing unused SCF overlap panels.
    let exact_support = input
        .density
        .iter()
        .take(input.nspin)
        .map(|density| kfock.retain_exact_blocks_for_density(density.view(), input.overlap.view()))
        .collect::<Result<Vec<_>>>()?;
    let parameter_table = kfock.parameter_table.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "compact KFOCK gradient replay is missing the prepared parameter table".to_string(),
        )
    })?;
    let live_cache_fields = kfock.live_cache_fields.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "compact KFOCK gradient replay is missing accepted get_gons fields".to_string(),
        )
    })?;
    let rotational_shell_scales = kfock.live_rotational_shell_scales.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "compact KFOCK gradient replay is missing rotational shell scales".to_string(),
        )
    })?;
    let local_correction_scales = kfock.local_correction_scales.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "compact KFOCK gradient replay is missing cluster-1 scale fields".to_string(),
        )
    })?;
    let eval_channel = |density: ArrayView2<'_, Real>,
                        exact_blocks: Arc<GxtbExactAoBlocks>|
     -> Result<GxtbKfockGradientIntermediates> {
        debug_assert!(
            matches!(
                exact_blocks.can_reuse_symmetric_reverse_product(density.view(), input.overlap.view()),
                Ok(true)
            ),
            "g-xTB exchange gradient requires symmetric density and overlap"
        );
        let density_overlap = exact_blocks.product(density.view(), input.overlap.view())?;
        let overlap_density = density_overlap.t();
        let half_overlap_density_overlap =
            exact_blocks.symmetric_product(overlap_density, input.overlap.view())? * 0.5;

        let onsite_fx_density_column = kfock_onsite_overlap_column(
            input.basis,
            density.view(),
            live_cache_fields.charge_scaled_lambda.view(),
        )?;
        let onsite_fx_density_overlap_diagonal = kfock_onsite_overlap_column(
            input.basis,
            density_overlap.view(),
            live_cache_fields.charge_scaled_lambda.view(),
        )?;

        let overlap_density_hadamard_source =
            gxtb_kfock_overlap_density_source_from_prepared_fields_in_blocks(
                input.basis,
                overlap_density.view(),
                density_overlap.view(),
                parameter_table,
                local_correction_scales,
                live_cache_fields,
                rotational_shell_scales.view(),
                input.structure.periodic,
                &exact_blocks,
                &kfock.matrix_pool,
            )?;
        let density_hadamard_source = if matches!(input.structure.periodic, PeriodicBoundary::None | PeriodicBoundary::Bulk) {
            gxtb_kfock_invariant_product_source_from_prepared_fields_in_blocks(
                input.basis,
                density.view(),
                parameter_table,
                live_cache_fields,
                rotational_shell_scales.view(),
                &exact_blocks,
            )?
        } else {
            gxtb_kfock_local_product_source_from_prepared_fields(
                input.basis,
                density.view(),
                live_cache_fields,
                rotational_shell_scales.view(),
            )?
        };
        Ok(GxtbKfockGradientIntermediates {
            exact_blocks,
            density_overlap,
            half_overlap_density_overlap,
            overlap_density_hadamard_source,
            density_hadamard_source,
            onsite_fx_density_column,
            onsite_fx_density_overlap_diagonal,
        })
    };
    if input.nspin == 2 && exact_support.len() == 2 {
        let mut iter = exact_support.into_iter();
        let blocks0 = iter.next().expect("checked len == 2");
        let blocks1 = iter.next().expect("checked len == 2");
        let (res0, res1) = crate::parallel::join_pair(
            || eval_channel(input.density[0].view(), blocks0),
            || eval_channel(input.density[1].view(), blocks1),
        );
        Ok(vec![res0?, res1?])
    } else {
        let mut density_evaluations = Vec::with_capacity(input.nspin);
        for (density, exact_blocks) in input
            .density
            .iter()
            .take(input.nspin)
            .zip(exact_support.into_iter())
        {
            density_evaluations.push(eval_channel(density.view(), exact_blocks)?);
        }
        Ok(density_evaluations)
    }
}

fn kfock_lower_overlap_handoff(
    blocks: &GxtbExactAoBlocks,
    density: ArrayView2<'_, Real>,
    density_overlap: ArrayView2<'_, Real>,
    first_destination: ArrayView2<'_, Real>,
    onsite_fx_density_column: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal: ArrayView1<'_, Real>,
    scale: Real,
) -> Result<Array2<Real>> {
    let nao = blocks.nao;
    if density.dim() != (nao, nao)
        || density_overlap.dim() != (nao, nao)
        || onsite_fx_density_column.len() != nao
        || onsite_fx_density_overlap_diagonal.len() != nao
        || onsite_fx_density_column
            .iter()
            .chain(onsite_fx_density_overlap_diagonal.iter())
            .any(|value| !value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB KFOCK overlap handoff needs ({nao},{nao}) matrices and {nao} finite onsite scales"
        )));
    }
    // Two 0.5-scaled column DAXPY seeds on the exact blocks, then P*X.
    let mut destination = Array2::<Real>::zeros((nao, nao));
    let d = density.as_standard_layout();
    let ds = density_overlap.as_standard_layout();
    let (d, ds) = (contiguous(&d), contiguous(&ds));
    let (a, b) = (onsite_fx_density_overlap_diagonal, onsite_fx_density_column);
    let workers = kfock_row_pass_workers(nao);
    for indices in &blocks.blocks {
        let views = split_ao_rows(destination.view_mut(), KFOCK_ROW_CHUNKS);
        crate::parallel::map_dynamic(views, workers, |chunk, mut rows| {
            let span = crate::parallel::chunk_range(nao, KFOCK_ROW_CHUNKS, chunk);
            let rows = rows.as_slice_mut().expect("row chunk of a standard matrix");
            for &row in rows_in_span(indices, &span) {
                let target = &mut rows[(row - span.start) * nao..][..nao];
                for &col in indices {
                    target[col] =
                        0.5 * a[col] * d[row * nao + col] + 0.5 * b[col] * ds[row * nao + col];
                }
            }
        });
    }
    blocks.add_scaled_product(&mut destination, density, first_destination, 1.0)?;
    Ok(scaled_symmetric_part(&destination, scale))
}

/// `(m + m^T) * scale` in one row-chunked pass.
fn scaled_symmetric_part(matrix: &Array2<Real>, scale: Real) -> Array2<Real> {
    let n = matrix.nrows();
    let source = matrix.as_standard_layout();
    let source = contiguous(&source);
    let mut out = Array2::<Real>::zeros((n, n));
    let views = split_ao_rows(out.view_mut(), KFOCK_ROW_CHUNKS);
    crate::parallel::map_dynamic(views, kfock_row_pass_workers(n), |chunk, mut rows| {
        let span = crate::parallel::chunk_range(n, KFOCK_ROW_CHUNKS, chunk);
        let rows = rows.as_slice_mut().expect("row chunk of a standard matrix");
        for row in span.clone() {
            let target = &mut rows[(row - span.start) * n..][..n];
            for col in 0..n {
                target[col] = (source[row * n + col] + source[col * n + row]) * scale;
            }
        }
    });
    out
}

/// Fixed AO row chunks of the exchange-gradient element passes. Every element
/// is written by one chunk, so the passes give the same bits for any
/// `TB_THREADS`.
const KFOCK_ROW_CHUNKS: usize = 128;
/// Matrix elements (a few ns each) per worker of an element pass.
const KFOCK_ELEMENTS_PER_WORKER: usize = 65_536;

fn kfock_row_pass_workers(nao: usize) -> usize {
    crate::parallel::thread_count(
        nao.min(KFOCK_ROW_CHUNKS),
        nao * nao,
        KFOCK_ELEMENTS_PER_WORKER,
    )
}

fn contiguous<'a>(matrix: &'a ndarray::CowArray<'_, Real, ndarray::Ix2>) -> &'a [Real] {
    matrix.as_slice().expect("standard-layout matrix is contiguous")
}

/// Split the rows of `matrix` into the fixed chunks `chunk_range(n, chunks, c)`.
fn split_ao_rows(mut matrix: ArrayViewMut2<'_, Real>, chunks: usize) -> Vec<ArrayViewMut2<'_, Real>> {
    let n = matrix.nrows();
    let mut views = Vec::with_capacity(chunks);
    for chunk in 0..chunks {
        let (head, tail) = matrix.split_at(ndarray::Axis(0), crate::parallel::chunk_range(n, chunks, chunk).len());
        views.push(head);
        matrix = tail;
    }
    views
}

/// The ascending exact-block indices inside `span`.
fn rows_in_span<'a>(indices: &'a [usize], span: &std::ops::Range<usize>) -> &'a [usize] {
    &indices[indices.partition_point(|&index| index < span.start)
        ..indices.partition_point(|&index| index < span.end)]
}

/// AO overlap adjoint of the released handoff. `first_products[spin]` is the
/// cluster-1 source plus `S*X` of that spin.
fn kfock_overlap_handoff_adjoint(
    input: DenseFockInput<'_>,
    scale: Real,
    spins: &[KfockSpinProducts<'_>],
    first_products: &[ArrayView2<'_, Real>],
) -> Result<Array2<Real>> {
    let nao = input.basis.nao();
    if scale == 0.0 {
        return Ok(Array2::<Real>::zeros((nao, nao)));
    }
    let spin_scale = gxtb_get_kfock_spin_scale(input.nspin)?;
    let eval_channel = |spin: usize| -> Result<Array2<Real>> {
        let density = input.density.get(spin).ok_or_else(|| {
            Error::InvalidInput(format!(
                "compact KFOCK gradient density count {} is smaller than nspin {}",
                input.density.len(),
                input.nspin
            ))
        })?;
        let (products, first) = spins.get(spin).zip(first_products.get(spin)).ok_or_else(|| {
            Error::InvalidInput(format!(
                "compact KFOCK gradient replay count {} is smaller than nspin {}",
                spins.len().min(first_products.len()),
                input.nspin
            ))
        })?;
        kfock_lower_overlap_handoff(
            products.exact_blocks,
            density.view(),
            products.density_overlap,
            first.view(),
            products.onsite_fx_density_column,
            products.onsite_fx_density_overlap_diagonal,
            0.25 * spin_scale * scale,
        )
    };
    // Spins run in order; each channel's element passes use the full team.
    let mut adjoint = eval_channel(0)?;
    for spin in 1..input.nspin {
        adjoint += &eval_channel(spin)?;
    }
    Ok(adjoint)
}

fn kfock_overlap_handoff_adjoint_for_input(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    scale: Real,
    prepared_density_evaluations: Option<&[GxtbKfockDensityEvaluation]>,
) -> Result<Array2<Real>> {
    let nao = input.basis.nao();
    let mut adjoint = Array2::<Real>::zeros((nao, nao));
    if scale == 0.0 {
        return Ok(adjoint);
    }

    let spin_scale = gxtb_get_kfock_spin_scale(input.nspin)?;
    for (spin, density) in input.density.iter().take(input.nspin).enumerate() {
        let owned_density_evaluation;
        let density_evaluation = if let Some(density_evaluations) = prepared_density_evaluations {
            density_evaluations.get(spin).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB prepared KFOCK replay count {} is smaller than nspin {}",
                    density_evaluations.len(),
                    input.nspin
                ))
            })?
        } else {
            owned_density_evaluation = kfock.evaluate_density_with_nspin(
                input.structure,
                input.basis,
                input.overlap.view(),
                density.view(),
                input.nspin,
            )?;
            &owned_density_evaluation
        };

        // x86 call 2 (`0x1bedefb`) retains the cluster-1 destination and adds
        // `S * density_terms` with unit alpha and beta. Both source buffers match
        // the live-qsh replay independently at roundoff precision.
        let mut first_dsymm_destination =
            density_evaluation.overlap_density_hadamard_source.clone();
        first_dsymm_destination += &input
            .overlap
            .dot(&density_evaluation.density_hadamard_source);

        // Before x86 call 3, two 0.5-scaled DAXPY loops seed the destination.
        // Their per-column coefficients are the two onsite-FX SYMV callbacks:
        // the `diag(S*P)` callback scales P, and the `diag(P)` callback scales
        // P*S. This is distinct from the finite get_kfock line-3211 update.
        let density_overlap = density.dot(input.overlap);
        let mut daxpy_seed = Array2::<Real>::zeros((nao, nao));
        for col in 0..nao {
            let density_scale = 0.5
                * density_evaluation
                    .source_stage
                    .onsite_fx_vectors
                    .onsite_fx_density_overlap_diagonal[col];
            let density_overlap_scale = 0.5
                * density_evaluation
                    .source_stage
                    .onsite_fx_vectors
                    .onsite_fx_density_column[col];
            for row in 0..nao {
                daxpy_seed[[row, col]] += density_scale * density[[row, col]]
                    + density_overlap_scale * density_overlap[[row, col]];
            }
        }
        let second_dsymm_destination = daxpy_seed + density.dot(&first_dsymm_destination);
        adjoint += &((&second_dsymm_destination + &second_dsymm_destination.t())
            * (0.25 * spin_scale * scale));
    }
    Ok(adjoint)
}

#[derive(Debug)]
struct GxtbKfockExplicitSourceAdjoints {
    gamma: Array2<Real>,
    atom_bond_order_damping: Array2<Real>,
}

struct MolecularExchangeParameters {
    reference_distances: Array2<Real>,
    pair_strength: Array2<Real>,
    pair_radius: Array2<Real>,
    shell_hubbard: Vec<Real>,
    average_exponent: Vec<Real>,
}

impl MolecularExchangeParameters {
    fn new(input: DenseFockInput<'_>) -> Result<Self> {
        let reference_distances = gxtb_mfx_reference_distances_from_tables(input.structure)?;
        let atom_parameters = gxtb_mfx_atom_parameters_from_tables(input.structure)?;
        let pair_strength = gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)?;
        let pair_radius = gxtb_bocorr_pair_radius_from_atom_parameters(&atom_parameters)?;
        let mut shell_hubbard = Vec::with_capacity(input.basis.nsh);
        let mut average_exponent = Vec::with_capacity(input.basis.nsh);
        for (shell, &atom) in input.basis.sh2at.iter().enumerate() {
            let local = shell - input.basis.ish_at[atom];
            let z = input.structure.elements[atom].atomic_number() as usize;
            shell_hubbard.push(gxtb_mfx_shell_hardness(z, local).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing g-xTB MFX shell hardness for Z={z}, local shell {local}"
                ))
            })?);
            average_exponent.push(gxtb_mfx_average_exponent(z, local).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing g-xTB MFX averaging exponent for Z={z}, local shell {local}"
                ))
            })?);
        }
        Ok(Self {
            reference_distances,
            pair_strength,
            pair_radius,
            shell_hubbard,
            average_exponent,
        })
    }

    fn effective_hardness(&self, basis: &BasisSet, i: usize, j: usize) -> Result<Real> {
        let xi = mfx_pair_average_exponent(self.average_exponent[i], self.average_exponent[j])?;
        gxtb_mfx_effective_pair_hardness(
            self.shell_hubbard[i],
            self.shell_hubbard[j],
            xi,
            i - basis.ish_at[basis.sh2at[i]],
            j - basis.ish_at[basis.sh2at[j]],
            false,
        )
    }
}

/// Contract the pairwise MFX gamma derivative directly with its AO adjoint.
///
/// `mfx_gamma_derivative_pair_matrices` materializes three full `nao x nao`
/// matrices although only the two atom-pair rectangles are nonzero.  This is
/// the same shell-pair radial kernel and the same low/high AO traversal used by
/// `pair_cross_block_inner`, reduced directly to the three Cartesian scalars.
fn mfx_gamma_derivative_pair_contraction(
    adjoint: ArrayView2<'_, Real>,
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    parameters: &MolecularExchangeParameters,
) -> Result<[Real; 3]> {
    let nao = basis.nao();
    if adjoint.dim() != (basis.nao(), basis.nao()) || distance <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB direct gamma contraction needs AO adjoint ({nao},{nao}) and positive distance, got {:?} and {distance}",
            adjoint.dim()
        )));
    }
    let high_shell_start = basis.ish_at[iat];
    let low_shell_start = basis.ish_at[jat];
    const MAX_ATOM_SHELLS: usize = 8;
    if basis.nsh_at[iat] > MAX_ATOM_SHELLS || basis.nsh_at[jat] > MAX_ATOM_SHELLS {
        return Err(Error::InvalidInput(format!(
            "g-xTB direct gamma contraction supports up to {MAX_ATOM_SHELLS} shells per atom"
        )));
    }
    let mut radial = [[0.0; MAX_ATOM_SHELLS]; MAX_ATOM_SHELLS];
    for local_high in 0..basis.nsh_at[iat] {
        let high_shell = high_shell_start + local_high;
        for local_low in 0..basis.nsh_at[jat] {
            let low_shell = low_shell_start + local_low;
            let effective_hardness =
                parameters.effective_hardness(basis, high_shell, low_shell)?;
            radial[local_high][local_low] =
                mfx_screened_gamma_radial_derivative_from_effective_hardness(
                    distance,
                    parameters.reference_distances[[iat, jat]],
                    effective_hardness,
                    gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
                )?;
        }
    }

    let low_range = active_atom_ao_range(basis, jat)?;
    let high_range = active_atom_ao_range(basis, iat)?;
    let mut contracted_radial = 0.0;
    for row in low_range.0..low_range.1 {
        let local_low = basis.ao2sh[row] - low_shell_start;
        for col in high_range.0..high_range.1 {
            let local_high = basis.ao2sh[col] - high_shell_start;
            contracted_radial += adjoint[[row, col]] * radial[local_high][local_low];
        }
    }
    for row in high_range.0..high_range.1 {
        let local_high = basis.ao2sh[row] - high_shell_start;
        for col in low_range.0..low_range.1 {
            let local_low = basis.ao2sh[col] - low_shell_start;
            contracted_radial += adjoint[[row, col]] * radial[local_high][local_low];
        }
    }
    Ok(std::array::from_fn(|direction| {
        contracted_radial * vector[direction] / distance
    }))
}

/// Reverse the source-backed finite KFOCK replay to its two explicit geometric
/// source matrices.
///
/// The released call topology is `L = C2 + (C1 + 0.5*S*X)*S`, followed by the
/// captured post-density_terms symmetric worker. For the final scalar
/// `0.5*Tr(P*F)`, this is the exact transpose of that staged-GEMM graph:
/// one loop-entry adjoint is propagated to `C2`, `C1`, and `X`, then through
/// the captured shell/atom Hadamard sources. The explicit evidence is the x86
/// staged DSYMM/DGEMM capture (including call 2 at `0x1bedefb`) and the final
/// `fcn.0801667b` post-density_terms symmetric worker. No formula or coefficient is
/// inferred from residuals. The restricted and unrestricted reverse results
/// are pinned against the retained forward replay by
/// `finite_runtime_exchange_split_matches_required_diagnostic_destinations`.

fn kfock_explicit_source_adjoints_for_compact_input(
    input: DenseFockInput<'_>,
    scale: Real,
    prepared_density_evaluations: &[GxtbKfockGradientIntermediates],
) -> Result<GxtbKfockExplicitSourceAdjoints> {
    let spins: Vec<_> = prepared_density_evaluations.iter().map(GxtbKfockGradientIntermediates::products).collect();
    kfock_explicit_source_adjoints(input, scale, &spins)
}

fn kfock_explicit_source_adjoints(
    input: DenseFockInput<'_>,
    scale: Real,
    prepared_density_evaluations: &[KfockSpinProducts<'_>],
) -> Result<GxtbKfockExplicitSourceAdjoints> {
    let nao = input.basis.nao();
    let nat = input.structure.natoms;
    if prepared_density_evaluations.len() < input.nspin || input.density.len() < input.nspin {
        return Err(Error::InvalidInput(format!(
            "compact g-xTB explicit source adjoint needs {} spin replays/densities, got {}/{}",
            input.nspin,
            prepared_density_evaluations.len(),
            input.density.len()
        )));
    }
    let ao2at = input.basis.ao2at.get(..nao).ok_or_else(|| {
        Error::InvalidInput("compact g-xTB explicit source adjoint basis has no AO atoms".into())
    })?;
    if ao2at.windows(2).any(|pair| pair[1] < pair[0]) || ao2at.iter().any(|&atom| atom >= nat) {
        return Err(Error::InvalidInput(
            "compact g-xTB explicit source adjoint needs AOs ordered by atom".into(),
        ));
    }
    // Atom-aligned fixed AO row chunks: one chunk owns its gamma rows and the
    // bond-order rows of its atoms, so each element keeps its serial order.
    let mut atom_ao = vec![0usize; nat + 1];
    for &atom in ao2at {
        atom_ao[atom + 1] += 1;
    }
    for atom in 0..nat {
        atom_ao[atom + 1] += atom_ao[atom];
    }
    let atom_work: Vec<usize> = (0..nat).map(|atom| (atom_ao[atom + 1] - atom_ao[atom]) * nao).collect();
    let chunks = crate::parallel::balanced_ranges(&atom_work, KFOCK_ROW_CHUNKS);
    let workers =
        crate::parallel::thread_count(chunks.len(), nao * nao, KFOCK_ELEMENTS_PER_WORKER);
    let spin_scale = gxtb_get_kfock_spin_scale(input.nspin)?;
    let loop_scale = -0.125 * spin_scale * scale;
    let factor = 2.0 * loop_scale;
    let mut gamma = Array2::<Real>::zeros((nao, nao));
    let mut atom_bond_order_damping = Array2::<Real>::zeros((nat, nat));

    for spin in 0..input.nspin {
        let density = &input.density[spin];
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "compact g-xTB explicit source adjoint density {spin} needs shape ({nao},{nao}), got {:?}",
                density.dim()
            )));
        }
        let density_evaluation = &prepared_density_evaluations[spin];
        // L = (P + P^T) k. For symmetric P and S, L*S = 2k*(P*S) and
        // 0.5*S*L*S = 2k*(0.5*S*P*S) are scaled copies of the forward products.
        let d = density.as_standard_layout();
        let ds = density_evaluation.density_overlap.as_standard_layout();
        let sds = density_evaluation.half_overlap_density_overlap.as_standard_layout();
        let (d, ds, sds) = (contiguous(&d), contiguous(&ds), contiguous(&sds));
        for indices in &density_evaluation.exact_blocks.blocks {
            let mut gamma_rest = gamma.view_mut();
            let mut damping_rest = atom_bond_order_damping.view_mut();
            let mut items = Vec::with_capacity(chunks.len());
            for atoms in &chunks {
                let rows = atom_ao[atoms.start]..atom_ao[atoms.end];
                let (gamma_rows, rest) = gamma_rest.split_at(ndarray::Axis(0), rows.len());
                gamma_rest = rest;
                let (damping_rows, rest) = damping_rest.split_at(ndarray::Axis(0), atoms.len());
                damping_rest = rest;
                items.push((rows, atoms.start, gamma_rows, damping_rows));
            }
            crate::parallel::map_dynamic(items, workers, |_, (rows, atom0, mut gamma_rows, mut damping_rows)| {
                let gamma_rows = gamma_rows.as_slice_mut().expect("row chunk of a standard matrix");
                let damping_rows =
                    damping_rows.as_slice_mut().expect("row chunk of a standard matrix");
                for &mu in rows_in_span(indices, &rows) {
                    let gamma_row = &mut gamma_rows[(mu - rows.start) * nao..][..nao];
                    let damping_row = &mut damping_rows[(ao2at[mu] - atom0) * nat..][..nat];
                    for &nu in indices {
                        let (mn, nm) = (mu * nao + nu, nu * nao + mu);
                        let overlap_density_term_adjoint = ds[mn] * factor;
                        let product_source_adjoint = sds[mn] * factor;
                        let overlap_density_term_weight = overlap_density_term_adjoint * ds[nm];
                        gamma_row[nu] += (d[mn] + d[nm]) * loop_scale * sds[mn]
                            + overlap_density_term_weight
                            + product_source_adjoint * d[mn];
                        damping_row[ao2at[nu]] += -4.0 * overlap_density_term_weight;
                    }
                }
            });
        }
    }

    Ok(GxtbKfockExplicitSourceAdjoints {
        gamma,
        atom_bond_order_damping,
    })
}

fn kfock_explicit_adjoint_gradient_sigma_for_compact_input(
    input: DenseFockInput<'_>,
    scale: Real,
    prepared_density_evaluations: &[GxtbKfockGradientIntermediates],
    radii: Option<gxtb::GammaExchangeTruncation>,
) -> Result<(Array2<Real>, Array2<Real>)> {
    let spins: Vec<_> = prepared_density_evaluations.iter().map(GxtbKfockGradientIntermediates::products).collect();
    kfock_explicit_adjoint_gradient_sigma(input, scale, &spins, radii)
}

fn kfock_explicit_adjoint_gradient_sigma(
    input: DenseFockInput<'_>,
    scale: Real,
    prepared_density_evaluations: &[KfockSpinProducts<'_>],
    radii: Option<gxtb::GammaExchangeTruncation>,
) -> Result<(Array2<Real>, Array2<Real>)> {
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_GXTB_EXCHANGE_DERIV_TIMING").is_some();
    let explicit_started = collect_timing.then(crate::time::Instant::now);
    if scale == 0.0 {
        return Ok((
            Array2::zeros((input.structure.natoms, 3)),
            Array2::zeros((3, 3)),
        ));
    }
    if !matches!(input.structure.periodic, PeriodicBoundary::None | PeriodicBoundary::Bulk) {
        return Err(Error::InvalidInput(
            "g-xTB scalar-adjoint KFOCK gradients require finite or bulk geometry".into(),
        ));
    }
    let explicit = kfock_explicit_source_adjoints(input, scale, prepared_density_evaluations)?;
    if let Some(started) = explicit_started {
        eprintln!(
            "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=scalar.explicit_adjoints total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    kfock_explicit_adjoint_gradient_sigma_from_source_adjoints(input, explicit, collect_timing, radii)
}

fn kfock_explicit_adjoint_gradient_sigma_from_source_adjoints(
    input: DenseFockInput<'_>,
    explicit: GxtbKfockExplicitSourceAdjoints,
    collect_timing: bool,
    radii: Option<gxtb::GammaExchangeTruncation>,
) -> Result<(Array2<Real>, Array2<Real>)> {
    if input.structure.periodic == PeriodicBoundary::Bulk {
        let (_, mut gradient, mut sigma) = crate::xtb::gxtb::exchange::periodic::mfx_with_truncation(
            input.structure, input.basis, radii, Some(explicit.gamma.view()))?;
        let (_, bo_gradient, bo_sigma) = crate::xtb::gxtb::exchange::periodic::bocorr(
            input.structure, Some(explicit.atom_bond_order_damping.view()))?;
        gradient += &bo_gradient;
        sigma += &bo_sigma;
        return Ok((gradient, sigma));
    }
    let nat = input.structure.natoms;
    let parameters = MolecularExchangeParameters::new(input)?;
    let started = collect_timing.then(crate::time::Instant::now);
    // Fixed chunks of `high` atoms, heaviest (largest `high`) first, each with
    // private partials summed in chunk order: identical bits for every worker
    // count.
    let chunks = nat.min(KFOCK_PAIR_CHUNKS).max(1);
    let workers = crate::parallel::thread_count(chunks, nat * nat / 2, KFOCK_PAIRS_PER_WORKER);
    let parts = crate::parallel::map_chunks(chunks, workers, |chunk| -> Result<(Vec<[Real; 3]>, [Real; 9])> {
        let mut gradient = vec![[0.0; 3]; nat];
        let mut sigma = [0.0; 9];
        for high in crate::parallel::chunk_range(nat, chunks, chunks - 1 - chunk) {
            for low in 0..high {
                let vector = [
                    input.structure.positions[high][0] - input.structure.positions[low][0],
                    input.structure.positions[high][1] - input.structure.positions[low][1],
                    input.structure.positions[high][2] - input.structure.positions[low][2],
                ];
                let r2 = vector.iter().map(|value| value * value).sum::<Real>();
                if r2 <= 1.0e-24 {
                    continue;
                }
                let distance = r2.sqrt();
                let gamma_derivatives = mfx_gamma_derivative_pair_contraction(
                    explicit.gamma.view(),
                    input.basis,
                    high,
                    low,
                    distance,
                    &vector,
                    &parameters,
                )?;
                let bocorr_derivatives = gxtb_bocorr_damping_derivative_pair_values_from_prepared(
                    nat,
                    high,
                    low,
                    distance,
                    &vector,
                    parameters.reference_distances.view(),
                    parameters.pair_strength.view(),
                    parameters.pair_radius.view(),
                )?;
                for alpha in 0..3 {
                    let gamma_value = gamma_derivatives[alpha];
                    let bocorr_value = explicit.atom_bond_order_damping[[low, high]]
                        * bocorr_derivatives[alpha]
                        + explicit.atom_bond_order_damping[[high, low]] * bocorr_derivatives[alpha];
                    let value = gamma_value + bocorr_value;
                    gradient[high][alpha] += value;
                    gradient[low][alpha] -= value;
                    for beta in 0..3 {
                        sigma[3 * alpha + beta] += value * vector[beta];
                    }
                }
            }
        }
        Ok((gradient, sigma))
    });
    let mut gradient = Array2::<Real>::zeros((nat, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    for part in parts {
        let (part_gradient, part_sigma) = part?;
        for atom in 0..nat {
            for alpha in 0..3 {
                gradient[[atom, alpha]] += part_gradient[atom][alpha];
            }
        }
        for alpha in 0..3 {
            for beta in 0..3 {
                sigma[[alpha, beta]] += part_sigma[3 * alpha + beta];
            }
        }
    }

    if let Some(started) = started {
        eprintln!(
            "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=scalar.pairs workers={workers} total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    Ok((gradient, sigma))
}

/// Fixed `high`-atom chunks of the explicit exchange pair derivative.
const KFOCK_PAIR_CHUNKS: usize = 128;
/// Atom pairs (one shell-pair radial block each) per worker.
const KFOCK_PAIRS_PER_WORKER: usize = 2_000;

fn kfock_hadamard_gradient_sigma_for_input_channel(
    kfock: &mut GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    scale: Real,
    channel: GxtbKfockDerivativeChannel,
) -> Result<(Array2<Real>, Array2<Real>)> {
    if scale != 0.0 {
        kfock.refresh_live_shell_charge_source_from_input(input, true)?;
        kfock.validate_input(input, None)?;
    }
    kfock_hadamard_gradient_sigma_for_prepared_input_channel(kfock, input, scale, channel, None)
}

fn kfock_hadamard_gradient_sigma_for_prepared_input_channel(
    kfock: &mut GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    scale: Real,
    channel: GxtbKfockDerivativeChannel,
    prepared_density_evaluations: Option<&[GxtbKfockDensityEvaluation]>,
) -> Result<(Array2<Real>, Array2<Real>)> {
    let nat = input.structure.natoms;
    let mut gradient = Array2::<Real>::zeros((nat, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    if scale == 0.0 {
        return Ok((gradient, sigma));
    }

    let nao = input.basis.nao();
    if input.structure.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "g-xTB recovered get_kfock Hadamard gradients are currently recovered for finite molecules only"
                .to_string(),
        ));
    }
    if input.overlap.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock gradient needs overlap shape ({nao},{nao}), got {:?}",
            input.overlap.dim()
        )));
    }

    let gradient_parameters = gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults();
    let zero_ao_derivative = Array2::<Real>::zeros((nao, nao));
    let zero_atom_derivative = Array2::<Real>::zeros((nat, nat));
    let reference_distances = gxtb_mfx_reference_distances_from_tables(input.structure)?;
    let prepared_bocorr = if channel != GxtbKfockDerivativeChannel::OverlapHandoff {
        let atom_parameters = gxtb_mfx_atom_parameters_from_tables(input.structure)?;
        Some((
            gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)?,
            gxtb_bocorr_pair_radius_from_atom_parameters(&atom_parameters)?,
        ))
    } else {
        None
    };
    let mut shell_hubbard = vec![0.0; input.basis.nsh];
    let mut average_exponent = vec![0.0; input.basis.nsh];
    for ish in 0..input.basis.nsh {
        let iat = input.basis.sh2at[ish];
        let local_shell = ish - input.basis.ish_at[iat];
        let atomic_number = input.structure.elements[iat].atomic_number() as usize;
        shell_hubbard[ish] =
            gxtb_mfx_shell_hardness(atomic_number, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                "missing g-xTB MFX shell hardness for Z={atomic_number}, local shell {local_shell}"
            ))
            })?;
        average_exponent[ish] =
            gxtb_mfx_average_exponent(atomic_number, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing g-xTB MFX averaging exponent for Z={atomic_number}, local shell {local_shell}"
                ))
            })?;
    }

    // The released destination is a Cartesian gradient, not a ledger of
    // atom-pair derivatives. KFOCK's directional replay is linear in all
    // three geometric sources, so assemble a complete source for each atomic
    // coordinate and replay it once. Keeping only one atom's three sources at
    // a time avoids an O(N*nao^2) memory ledger while reducing dense replays
    // from 3*N*(N-1)/2 to 3*N.
    for iat in 0..nat {
        let active_ao_range = Some(active_atom_ao_range(input.basis, iat)?);
        let mut overlap_coordinate_derivatives: Option<[Array2<Real>; 3]> = (channel
            != GxtbKfockDerivativeChannel::ExplicitMullikenBocorr)
            .then(|| std::array::from_fn(|_| Array2::<Real>::zeros((nao, nao))));
        let mut gamma_coordinate_derivatives: Option<[Array2<Real>; 3]> = (channel
            != GxtbKfockDerivativeChannel::OverlapHandoff)
            .then(|| std::array::from_fn(|_| Array2::<Real>::zeros((nao, nao))));
        let mut bocorr_coordinate_derivatives: Option<[Array2<Real>; 3]> = (channel
            != GxtbKfockDerivativeChannel::OverlapHandoff)
            .then(|| std::array::from_fn(|_| Array2::<Real>::zeros((nat, nat))));

        for other in 0..nat {
            if other == iat {
                continue;
            }
            let (high, low, positive) = if iat > other {
                (iat, other, true)
            } else {
                (other, iat, false)
            };
            let vector = [
                input.structure.positions[high][0] - input.structure.positions[low][0],
                input.structure.positions[high][1] - input.structure.positions[low][1],
                input.structure.positions[high][2] - input.structure.positions[low][2],
            ];
            let r2 = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
            if r2 <= 1.0e-24 {
                continue;
            }
            let distance = r2.sqrt();
            let overlap_derivatives =
                if channel != GxtbKfockDerivativeChannel::ExplicitMullikenBocorr {
                    Some(fixed_basis_overlap_derivative_pair_matrices(
                        input.basis,
                        high,
                        low,
                        r2,
                        &vector,
                    )?)
                } else {
                    None
                };
            let gamma_derivatives = if channel != GxtbKfockDerivativeChannel::OverlapHandoff {
                Some(mfx_gamma_derivative_pair_matrices(
                    input.basis,
                    high,
                    low,
                    distance,
                    &vector,
                    reference_distances[[high, low]],
                    &shell_hubbard,
                    &average_exponent,
                    gradient_parameters,
                )?)
            } else {
                None
            };
            let bocorr_derivatives = if channel != GxtbKfockDerivativeChannel::OverlapHandoff {
                let (pair_strength, pair_radius) = prepared_bocorr
                    .as_ref()
                    .expect("prepared bond-order parameters");
                Some(gxtb_bocorr_damping_derivative_pair_matrices_from_prepared(
                    nat,
                    high,
                    low,
                    distance,
                    &vector,
                    reference_distances.view(),
                    pair_strength.view(),
                    pair_radius.view(),
                )?)
            } else {
                None
            };
            for direction in 0..3 {
                if let (Some(coordinate), Some(pair)) = (
                    overlap_coordinate_derivatives.as_mut(),
                    overlap_derivatives.as_ref(),
                ) {
                    if positive {
                        coordinate[direction] += &pair[direction];
                    } else {
                        coordinate[direction] -= &pair[direction];
                    }
                }
                if let (Some(coordinate), Some(pair)) = (
                    gamma_coordinate_derivatives.as_mut(),
                    gamma_derivatives.as_ref(),
                ) {
                    if positive {
                        coordinate[direction] += &pair[direction];
                    } else {
                        coordinate[direction] -= &pair[direction];
                    }
                }
                if let (Some(coordinate), Some(pair)) = (
                    bocorr_coordinate_derivatives.as_mut(),
                    bocorr_derivatives.as_ref(),
                ) {
                    if positive {
                        coordinate[direction] += &pair[direction];
                    } else {
                        coordinate[direction] -= &pair[direction];
                    }
                }
            }
        }

        for direction in 0..3 {
            let overlap_source = overlap_coordinate_derivatives
                .as_ref()
                .map(|sources| sources[direction].view())
                .unwrap_or_else(|| zero_ao_derivative.view());
            let gamma_source = gamma_coordinate_derivatives
                .as_ref()
                .map(|sources| sources[direction].view())
                .unwrap_or_else(|| zero_ao_derivative.view());
            let bocorr_source = bocorr_coordinate_derivatives
                .as_ref()
                .map(|sources| sources[direction].view())
                .unwrap_or_else(|| zero_atom_derivative.view());
            let mut directional_derivative = 0.0;
            for spin in 0..input.nspin {
                let fock_derivative = if kfock.live_shell_charges.is_some()
                    && matches!(
                        channel,
                        GxtbKfockDerivativeChannel::ExplicitMullikenBocorr
                            | GxtbKfockDerivativeChannel::OverlapHandoff
                    ) {
                    live_qsh_kfock_directional_fock_derivative(
                        kfock,
                        input,
                        input.density[spin].view(),
                        overlap_source,
                        gamma_source,
                        bocorr_source,
                        false,
                        active_ao_range,
                        prepared_density_evaluations
                            .and_then(|density_evaluations| density_evaluations.get(spin)),
                    )?
                } else {
                    kfock_hadamard_directional_fock_derivative_with_prepared_evaluation(
                        kfock,
                        input,
                        input.density[spin].view(),
                        overlap_source,
                        gamma_source,
                        bocorr_source,
                        prepared_density_evaluations
                            .and_then(|density_evaluations| density_evaluations.get(spin)),
                    )?
                };
                directional_derivative += scale
                    * mfx_energy_from_fock(fock_derivative.view(), input.density[spin].view())?;
            }
            gradient[[iat, direction]] = directional_derivative;
        }
    }

    for iat in 0..nat {
        for alpha in 0..3 {
            for beta in 0..3 {
                sigma[[alpha, beta]] +=
                    gradient[[iat, alpha]] * input.structure.positions[iat][beta];
            }
        }
    }

    Ok((gradient, sigma))
}

fn add_kfock_hadamard_gradient_sigma_for_input(
    kfock: Option<&mut GxtbKfockDenseFock>,
    input: DenseFockInput<'_>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    scale: Real,
) -> Result<()> {
    let Some(kfock) = kfock else {
        if scale == 0.0 {
            return Ok(());
        }
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock Hadamard gradient needs recovered runtime state; got scale {scale}"
        )));
    };
    let (component_gradient, component_sigma) = kfock_hadamard_gradient_sigma_for_input_channel(
        kfock,
        input,
        scale,
        GxtbKfockDerivativeChannel::All,
    )?;
    if gradient.dim() != component_gradient.dim() || sigma.dim() != component_sigma.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock derivative targets have shapes {:?}/{:?}, expected {:?}/{:?}",
            gradient.dim(),
            sigma.dim(),
            component_gradient.dim(),
            component_sigma.dim()
        )));
    }
    *gradient += &component_gradient;
    *sigma += &component_sigma;
    Ok(())
}

/// Fixed-basis AO-overlap derivative for one finite atom pair and Cartesian
/// displacement. Exchange and spin response share this integral owner.
pub(crate) fn fixed_basis_overlap_derivative_pair_matrix(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    r2: Real,
    vector: &[Real; 3],
    direction: usize,
) -> Result<Array2<Real>> {
    if direction >= 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB overlap derivative direction must be 0..3, got {direction}"
        )));
    }
    Ok(
        fixed_basis_overlap_derivative_pair_matrices(basis, iat, jat, r2, vector)?[direction]
            .clone(),
    )
}

/// Evaluate all Cartesian components from one `multipole_grad_cgto` traversal.
/// That kernel already returns x/y/z together; calling it separately for each
/// component tripled every shell-pair integral in finite KFOCK gradients.
fn fixed_basis_overlap_derivative_pair_matrices(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    r2: Real,
    vector: &[Real; 3],
) -> Result<[Array2<Real>; 3]> {
    let nao = basis.nao();
    let mut derivatives = std::array::from_fn(|_| Array2::zeros((nao, nao)));
    let ish0 = basis.ish_at[iat];
    let jsh0 = basis.ish_at[jat];

    for local_i in 0..basis.nsh_at[iat] {
        let ish = ish0 + local_i;
        let cgto_i = gxtb_exchange_cgto_for_shell(basis, iat, ish)?;
        let iao0 = basis.iao_sh[ish];
        let ni = basis.nao_sh[ish];

        for local_j in 0..basis.nsh_at[jat] {
            let jsh = jsh0 + local_j;
            let cgto_j = gxtb_exchange_cgto_for_shell(basis, jat, jsh)?;
            let jao0 = basis.iao_sh[jsh];
            let nj = basis.nao_sh[jsh];

            let (_, _, _, dstmp, _, _, _, _) =
                multipole_grad_cgto(cgto_j, cgto_i, r2, vector, basis.intcut);

            for nu in 0..nj {
                for mu in 0..ni {
                    for direction in 0..3 {
                        let value = dstmp[direction][[nu, mu]];
                        derivatives[direction][[jao0 + nu, iao0 + mu]] = value;
                        derivatives[direction][[iao0 + mu, jao0 + nu]] = value;
                    }
                }
            }
        }
    }

    Ok(derivatives)
}

pub(crate) fn mfx_gamma_derivative_pair_matrix(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    direction: usize,
    reference_distance: Real,
    shell_hubbard: &[Real],
    average_exponent: &[Real],
    parameters: gxtb::exchange::mulliken::Kernel,
) -> Result<Array2<Real>> {
    if direction >= 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB gamma derivative direction must be 0..3, got {direction}"
        )));
    }
    Ok(mfx_gamma_derivative_pair_matrices(
        basis,
        iat,
        jat,
        distance,
        vector,
        reference_distance,
        shell_hubbard,
        average_exponent,
        parameters,
    )?[direction]
        .clone())
}

fn mfx_gamma_derivative_pair_matrices(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    reference_distance: Real,
    shell_hubbard: &[Real],
    average_exponent: &[Real],
    parameters: gxtb::exchange::mulliken::Kernel,
) -> Result<[Array2<Real>; 3]> {
    let nao = basis.nao();
    let mut derivatives = std::array::from_fn(|_| Array2::zeros((nao, nao)));
    let ish0 = basis.ish_at[iat];
    let jsh0 = basis.ish_at[jat];

    for local_i in 0..basis.nsh_at[iat] {
        let ish = ish0 + local_i;
        let iao0 = basis.iao_sh[ish];
        let ni = basis.nao_sh[ish];

        for local_j in 0..basis.nsh_at[jat] {
            let jsh = jsh0 + local_j;
            let jao0 = basis.iao_sh[jsh];
            let nj = basis.nao_sh[jsh];
            let xi = mfx_pair_average_exponent(average_exponent[ish], average_exponent[jsh])?;
            let effective_hardness = gxtb_mfx_effective_pair_hardness(
                shell_hubbard[ish],
                shell_hubbard[jsh],
                xi,
                local_i,
                local_j,
                false,
            )?;
            let radial_derivative = mfx_screened_gamma_radial_derivative_from_effective_hardness(
                distance,
                reference_distance,
                effective_hardness,
                parameters,
            )?;
            for direction in 0..3 {
                let value = radial_derivative * vector[direction] / distance;
                for mu in 0..ni {
                    for nu in 0..nj {
                        derivatives[direction][[iao0 + mu, jao0 + nu]] = value;
                        derivatives[direction][[jao0 + nu, iao0 + mu]] = value;
                    }
                }
            }
        }
    }

    Ok(derivatives)
}

#[cfg(all(test, feature = "gxtb-audit"))]
pub(crate) fn gxtb_bocorr_damping_derivative_pair_matrix(
    structure: &Structure,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    direction: usize,
) -> Result<Array2<Real>> {
    if direction >= 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO derivative pair is invalid: iat={iat}, jat={jat}, direction={direction}, distance={distance}"
        )));
    }
    let damping_widths = gxtb_mfx_reference_distances_from_tables(structure)?;
    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(structure)?;
    let pair_strength = gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)?;
    let pair_radius = gxtb_bocorr_pair_radius_from_atom_parameters(&atom_parameters)?;
    Ok(gxtb_bocorr_damping_derivative_pair_matrices_from_prepared(
        structure.natoms,
        iat,
        jat,
        distance,
        vector,
        damping_widths.view(),
        pair_strength.view(),
        pair_radius.view(),
    )?[direction]
        .clone())
}

fn gxtb_bocorr_damping_derivative_pair_matrices_from_prepared(
    nat: usize,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    damping_widths: ArrayView2<'_, Real>,
    pair_strength: ArrayView2<'_, Real>,
    pair_radius: ArrayView2<'_, Real>,
) -> Result<[Array2<Real>; 3]> {
    let values = gxtb_bocorr_damping_derivative_pair_values_from_prepared(
        nat,
        iat,
        jat,
        distance,
        vector,
        damping_widths,
        pair_strength,
        pair_radius,
    )?;
    let mut derivatives = std::array::from_fn(|_| Array2::<Real>::zeros((nat, nat)));
    for direction in 0..3 {
        derivatives[direction][[iat, jat]] = values[direction];
        derivatives[direction][[jat, iat]] = values[direction];
    }
    Ok(derivatives)
}

fn gxtb_bocorr_damping_derivative_pair_values_from_prepared(
    nat: usize,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    damping_widths: ArrayView2<'_, Real>,
    pair_strength: ArrayView2<'_, Real>,
    pair_radius: ArrayView2<'_, Real>,
) -> Result<[Real; 3]> {
    let [radial, _] = gxtb_bocorr_damping_radial_derivatives(
        nat,
        iat,
        jat,
        distance,
        damping_widths,
        pair_strength,
        pair_radius,
    )?;
    Ok(vector.map(|value| radial * value / distance))
}

fn gxtb_bocorr_damping_radial_derivatives(
    nat: usize,
    iat: usize,
    jat: usize,
    distance: Real,
    damping_widths: ArrayView2<'_, Real>,
    pair_strength: ArrayView2<'_, Real>,
    pair_radius: ArrayView2<'_, Real>,
) -> Result<[Real; 2]> {
    if iat >= nat || jat >= nat || distance <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB prepared BO derivative pair is invalid: iat={iat}, jat={jat}, distance={distance}"
        )));
    }
    for (label, matrix) in [
        ("width", damping_widths),
        ("strength", pair_strength),
        ("radius", pair_radius),
    ] {
        if matrix.dim() != (nat, nat) {
            return Err(Error::InvalidInput(format!(
                "g-xTB prepared BO {label} matrix has shape {:?}, expected ({nat},{nat})",
                matrix.dim()
            )));
        }
    }
    let width = damping_widths[[iat, jat]];
    if width <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO derivative damping width ({iat},{jat}) must be positive, got {width}"
        )));
    }
    let argument = -GXTB_BOCORR_DAMPING_STEEPNESS * (distance - pair_radius[[iat, jat]]) / width;
    let radial_derivative =
        -pair_strength[[iat, jat]] * GXTB_BOCORR_DAMPING_STEEPNESS * (-argument * argument).exp()
            / (std::f64::consts::PI.sqrt() * width);
    Ok([
        radial_derivative,
        2.0 * argument * GXTB_BOCORR_DAMPING_STEEPNESS / width * radial_derivative,
    ])
}

fn gxtb_exchange_cgto_for_shell(basis: &BasisSet, atom: usize, shell: usize) -> Result<&Cgto> {
    let local_shell = shell - basis.ish_at[atom];
    let atom_type =
        basis.atom_types.get(atom).copied().ok_or_else(|| {
            Error::InvalidInput(format!("missing g-xTB basis type for atom {atom}"))
        })?;
    let shell_type = basis.sh2type.get(shell).copied().ok_or_else(|| {
        Error::InvalidInput(format!("missing g-xTB basis shell type for shell {shell}"))
    })?;
    let ntypes = basis.nsh_id.len().max(1);
    let index = local_shell
        .checked_mul(ntypes)
        .and_then(|base| base.checked_add(shell_type))
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "overflow while locating g-xTB CGTO for atom {atom}, shell {shell}"
            ))
        })?;

    basis
        .cgtos
        .get(index)
        .and_then(|by_type| by_type.first())
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "missing g-xTB CGTO for atom {atom}, shell {shell}, local shell {local_shell}, shell type {shell_type}, atom type {atom_type}, index {index}"
            ))
        })
}

/// `F += K - 0.5 S (v_mu + v_nu)` in one row-contiguous pass, with the same
/// per-element operation order as a separate add followed by the lowering.
/// Fixed row chunks run on the `TB_THREADS` cohort; every element is
/// independent, so the result does not depend on the worker count.
fn add_exchange_and_shell_lowering(
    fock: &mut Array2<Real>,
    exchange: &Array2<Real>,
    overlap: &Array2<Real>,
    ao_response: &[Real],
) {
    const ROWS_PER_CHUNK: usize = 16;
    const MIN_ELEMENTS_PER_WORKER: usize = 1 << 17;
    let n = ao_response.len();
    let square = (n, n);
    let lower_row = |f: &mut [Real], k: &[Real], s: &[Real], row_response: Real| {
        for (((f, k), s), v) in f.iter_mut().zip(k).zip(s).zip(ao_response) {
            let sum = *f + *k;
            *f = sum - 0.5 * *s * (row_response + *v);
        }
    };
    if fock.dim() == square && exchange.dim() == square && overlap.dim() == square {
        if let (Some(k), Some(s)) = (exchange.as_slice(), overlap.as_slice()) {
            if let Some(f) = fock.as_slice_mut() {
                if n == 0 {
                    return;
                }
                let chunks: Vec<(usize, &mut [Real])> =
                    f.chunks_mut(ROWS_PER_CHUNK * n).enumerate().collect();
                let workers =
                    crate::parallel::thread_count(chunks.len(), n * n, MIN_ELEMENTS_PER_WORKER);
                crate::parallel::map_dynamic(chunks, workers, |_, (chunk, rows)| {
                    let first = chunk * ROWS_PER_CHUNK;
                    for (local, f_row) in rows.chunks_mut(n).enumerate() {
                        let row = first + local;
                        let offset = row * n;
                        lower_row(
                            f_row,
                            &k[offset..offset + n],
                            &s[offset..offset + n],
                            ao_response[row],
                        );
                    }
                });
                return;
            }
        }
    }
    for row in 0..n {
        let row_response = ao_response[row];
        for col in 0..n {
            let sum = fock[[row, col]] + exchange[[row, col]];
            fock[[row, col]] = sum - 0.5 * overlap[[row, col]] * (row_response + ao_response[col]);
        }
    }
}

fn gxtb_mfx_energy_for_input(
    mfx: &MullikenFock,
    input: DenseFockInput<'_>,
    term_weights: GxtbExchangeTermWeights,
) -> Result<Real> {
    mfx.validate_input(input, None)?;
    let mut energy = 0.0;
    for spin in 0..input.nspin {
        let fock = gxtb_scaled_mfx_fock_for_density(
            input,
            mfx.gamma.view(),
            input.density[spin].view(),
            term_weights,
        )?;
        energy += mfx_energy_from_fock(fock.view(), input.density[spin].view())?;
    }
    Ok(energy)
}

impl DenseFockContribution for Fock {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn set_periodic_translation_blocks_active(&mut self, active: bool) {
        if let Some(kfock) = self.kfock_mut() {
            kfock.set_periodic_translation_blocks_active(active);
        }
        self.next_fock_cache = None;
        self.exchange_generation_result = None;
        self.gradient_products = None;
    }

    fn preserves_exact_scf_blocks(&self) -> bool {
        // Released default topology. KFOCK is composed solely from P/S
        // products, shell-local Hadamard fields, and a final overlap lowering;
        // therefore an exact zero overlap coupling cannot create an off-block
        // Fock entry. Keep diagnostic MFX/OFX combinations conservative until
        // they have their own isolated block-preservation pins.
        self.uses_combined_exchange_topology()
    }

    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        self.add_fock_for_generation(input, fock, None)
    }

    fn add_fock_for_generation(
        &mut self,
        input: DenseFockInput<'_>,
        fock: &mut [Array2<Real>],
        generation: Option<DenseFockStateGeneration>,
    ) -> Result<()> {
        // A Fock build of any other state ends the labelled one.
        if self.gradient_products.as_ref().is_some_and(|products| generation != Some(products.key.generation)) {
            self.gradient_products = None;
        }
        if self.uses_combined_exchange_topology() {
            if let Some(local) = &self.local_response {
                let densities = input.density.get(..input.nspin).ok_or_else(||
                    Error::InvalidInput("local-response spin count exceeds density channels".into()))?;
                let matrices = fock.get_mut(..input.nspin).ok_or_else(||
                    Error::InvalidInput("local-response spin count exceeds Fock channels".into()))?;
                local.add_fock(input.overlap, densities, matrices)?;
            }
        }
        // Released default topology: the paper MFX/OFX diagnostic owners are
        // inactive and the final KFOCK cache is the sole dense owner.  Apply
        // that cache and its shell-potential handoff directly to the caller's
        // Fock matrices.  Building `SourceGeneratorOutput` here
        // allocated three additional AO matrices per spin and then cloned the
        // whole object during restricted spin lowering, although none of those
        // diagnostic planes survive this boundary.
        if self.uses_combined_exchange_topology() {
            let charge_qsh = input.charge_shell_charges.ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB released KFOCK source needs charge-channel shell charges".to_string(),
                )
            })?;
            // The labelled build consumes its energy's cache; a build of any
            // other state leaves it pending for its own generation.
            let cached = self
                .next_fock_cache
                .take_if(|cache| cache.matches(generation, input));
            let cache_hit = cached.is_some();
            let kfock = self.kfock_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB released KFOCK source is missing its runtime state".to_string(),
                )
            })?;
            if !cache_hit {
                kfock.refresh_live_shell_charge_source_from_input(input, true)?;
            }
            kfock.validate_input(input, Some(fock.len()))?;
            if charge_qsh.len() != input.basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "g-xTB released KFOCK charge shell source has length {}, expected {}",
                    charge_qsh.len(),
                    input.basis.nsh
                )));
            }
            let collect_timing = diagnostic_env_var_os!("TB_DEBUG_GXTB_KFOCK_TIMING").is_some();
            let total_started = crate::time::Instant::now();
            let mut scalar_response = Array1::<Real>::zeros(input.basis.nsh);
            let mut scalar_elapsed = std::time::Duration::default();
            let fock_started = crate::time::Instant::now();
            // Spin deltas are applied together with the shell lowering below,
            // after every spin has contributed to the shell response.
            let mut fresh_deltas = Vec::new();
            if let Some(cache) = &cached {
                let scalar_started = crate::time::Instant::now();
                for response in &cache.scalar_responses {
                    scalar_response += response;
                }
                scalar_elapsed = scalar_started.elapsed();
            } else if input.nspin == 2 {
                let blocks0 =
                    kfock.exact_blocks_for_density(input.density[0].view(), input.overlap.view())?;
                let blocks1 =
                    kfock.exact_blocks_for_density(input.density[1].view(), input.overlap.view())?;
                let kfock_ref: &GxtbKfockDenseFock = &*kfock;
                let (res0, res1) = crate::parallel::join_pair(
                    || {
                        kfock_ref
                            .production_cache_and_scalar_response_with_nspin_and_exact_blocks(
                                input.structure,
                                input.basis,
                                input.overlap.view(),
                                input.density[0].view(),
                                input.nspin,
                                Some(&blocks0),
                            )
                    },
                    || {
                        kfock_ref
                            .production_cache_and_scalar_response_with_nspin_and_exact_blocks(
                                input.structure,
                                input.basis,
                                input.overlap.view(),
                                input.density[1].view(),
                                input.nspin,
                                Some(&blocks1),
                            )
                    },
                );
                let (delta0, response0) = res0?;
                let (delta1, response1) = res1?;
                scalar_response += &response0;
                scalar_response += &response1;
                fresh_deltas.push(delta0);
                fresh_deltas.push(delta1);
            } else {
                // One product set returns both the AO cache and the shell
                // response for each spin.
                for spin in 0..input.nspin {
                    let blocks = kfock.exact_blocks_for_density(
                        input.density[spin].view(),
                        input.overlap.view(),
                    )?;
                    let (delta, response) = kfock
                        .production_cache_and_scalar_response_with_nspin_and_exact_blocks(
                            input.structure,
                            input.basis,
                            input.overlap.view(),
                            input.density[spin].view(),
                            input.nspin,
                            Some(&blocks),
                        )?;
                    scalar_response += &response;
                    fresh_deltas.push(delta);
                }
            }
            let fock_elapsed = fock_started.elapsed();
            let shell_lowering_started = crate::time::Instant::now();
            let ao_response: Vec<Real> = input
                .basis
                .ao2sh
                .iter()
                .take(input.basis.nao())
                .map(|&shell| scalar_response[shell])
                .collect();
            for spin in 0..input.nspin {
                let delta = match &cached {
                    Some(cache) => &cache.ao_caches[spin],
                    None => &fresh_deltas[spin],
                };
                add_exchange_and_shell_lowering(
                    &mut fock[spin],
                    delta,
                    input.overlap,
                    &ao_response,
                );
            }
            if let Some(kfock) = self.kfock_mut() {
                let used = cached.into_iter().flat_map(|cache| cache.ao_caches);
                for delta in fresh_deltas.into_iter().chain(used) {
                    kfock.matrix_pool.recycle(delta);
                }
            }
            let shell_lowering_elapsed = shell_lowering_started.elapsed();
            if collect_timing {
                eprintln!(
                    "DBG_GXTB_KFOCK_ADD nao={} scalar_ms={:.6} cache_ms={:.6} shell_lowering_ms={:.6} total_ms={:.6}",
                    input.basis.nao(),
                    scalar_elapsed.as_secs_f64() * 1.0e3,
                    fock_elapsed.as_secs_f64() * 1.0e3,
                    shell_lowering_elapsed.as_secs_f64() * 1.0e3,
                    total_started.elapsed().as_secs_f64() * 1.0e3,
                );
            }
            if diagnostic_env_var_os!(GXTB_EXCHANGE_TRACE_ENV).is_some() {
                eprintln!(
                    "DBG_GXTB_EXCHANGE_SOURCES vsh_exchange={:?}",
                    scalar_response
                );
            }
            self.last_shell_potential_handoff = Some(scalar_response);
            return Ok(());
        }

        let sources = self.source_generator_for_density_with_shell_charges(
            input.structure,
            input.basis,
            input.overlap,
            input.density,
            input.nspin,
            input.charge_shell_charges,
        )?;
        if diagnostic_env_var_os!(GXTB_EXCHANGE_TRACE_ENV).is_some() {
            eprintln!(
                "DBG_GXTB_EXCHANGE_SOURCES vsh_exchange={:?}",
                sources.vsh_exchange
            );
        }
        let shell_potential_handoff = sources.vsh_exchange.column(0).to_owned();
        gxtb_apply_exchange_sources_to_spin_fock(
            input.basis,
            input.overlap,
            &sources,
            fock,
            input.nspin,
        )?;
        self.last_shell_potential_handoff = Some(shell_potential_handoff);
        Ok(())
    }

    fn last_shell_potential_handoff(&self) -> Option<ArrayView1<'_, Real>> {
        self.last_shell_potential_handoff
            .as_ref()
            .map(|handoff| handoff.view())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        self.energy_for_generation(input, None)
    }

    fn energy_for_generation(
        &mut self,
        input: DenseFockInput<'_>,
        generation: Option<DenseFockStateGeneration>,
    ) -> Result<Real> {
        let local_energy = match &self.local_response {
            Some(local) => local.energy(input.overlap, input.density.get(..input.nspin).ok_or_else(||
                Error::InvalidInput("local-response spin count exceeds density channels".into()))?)?,
            None => 0.0,
        };
        // A new energy state replaces the products and cache of the previous
        // one; their matrices become this build's workspace.
        self.recycle_previous_state();
        if let Some(external) = self
            .exchange_generation_result
            .take()
            .filter(|external| generation == Some(external.generation))
        {
            if external.shell_potential_handoff.len() != input.basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "external g-xTB KFOCK shell response has length {}, expected {}",
                    external.shell_potential_handoff.len(),
                    input.basis.nsh
                )));
            }
            self.last_shell_potential_handoff = Some(external.shell_potential_handoff);
            return Ok(external.energy + local_energy);
        }
        if self.uses_combined_exchange_topology() {
            input.charge_shell_charges.ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB released KFOCK energy needs charge-channel shell charges".to_string(),
                )
            })?;
            let kfock = self.kfock_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB released KFOCK energy is missing its runtime state".to_string(),
                )
            })?;
            kfock.refresh_live_shell_charge_source_from_input(input, true)?;
            kfock.validate_input(input, None)?;
            let blocks = (0..input.nspin)
                .map(|spin| {
                    kfock.exact_blocks_for_density(input.density[spin].view(), input.overlap.view())
                })
                .collect::<Result<Vec<_>>>()?;
            let kfock_ref: &GxtbKfockDenseFock = &*kfock;
            let evaluate = |spin: usize| -> Result<(Array2<Real>, Array1<Real>, Real, Option<KfockGradientProducts>)> {
                let (cache, scalar_response, products) = kfock_ref.production_cache_with_gradient_products(
                    input.structure,
                    input.basis,
                    input.overlap.view(),
                    input.density[spin].view(),
                    input.nspin,
                    &blocks[spin],
                )?;
                let e = mfx_energy_from_fock(cache.view(), input.density[spin].view())?;
                Ok((cache, scalar_response, e, products))
            };
            let results = if input.nspin == 2 {
                let (res0, res1) = crate::parallel::join_pair(|| evaluate(0), || evaluate(1));
                vec![res0?, res1?]
            } else {
                (0..input.nspin).map(evaluate).collect::<Result<Vec<_>>>()?
            };
            let mut energy = 0.0;
            let mut ao_caches = Vec::with_capacity(input.nspin);
            let mut scalar_responses = Vec::with_capacity(input.nspin);
            let mut spins = Vec::with_capacity(input.nspin);
            for ((cache, scalar_response, e, products), blocks) in results.into_iter().zip(blocks) {
                energy += e;
                ao_caches.push(cache);
                scalar_responses.push(scalar_response);
                spins.extend(products.map(|products| (blocks, products)));
            }
            // Only a driver-labelled state is known to stay unchanged.
            if let (Some(generation), true) = (generation, spins.len() == input.nspin) {
                self.gradient_products = Some(Arc::new(GxtbRetainedGradientProducts {
                    key: GxtbGradientProductKey::new(input, generation),
                    spins,
                }));
            }
            if let Some(generation) = generation {
                self.next_fock_cache = Some(GxtbNextFockCache {
                    generation,
                    ao_caches,
                    scalar_responses,
                });
            }
            return Ok(energy + local_energy);
        }

        let e_mfx = if self.term_weights.mfx == 0.0 {
            0.0
        } else {
            gxtb_mfx_energy_for_input(self.mfx(), input, self.term_weights)?
        };
        let e_ofx = if self.term_weights.ofx == 0.0 {
            0.0
        } else {
            self.ofx_mut().energy(input)?
        };
        let combined_weight = self.term_weights.combined_exchange;
        let e_combined = kfock_hadamard_energy(self.kfock_mut(), input, combined_weight)?;
        let separate_exchange_total = self.term_weights.mfx * e_mfx + self.term_weights.ofx * e_ofx;
        let total = separate_exchange_total + self.term_weights.combined_exchange * e_combined;
        if diagnostic_env_var_os!(GXTB_EXCHANGE_TRACE_ENV).is_some() {
            eprintln!(
                "DBG_GXTB_EXCHANGE e_mfx={:.16e} e_ofx={:.16e} e_combined_exchange={:.16e} total={:.16e} separate_exchange_total={:.16e} weight_mfx={:.16e} weight_ofx={:.16e} weight_combined_exchange={:.16e}",
                e_mfx,
                e_ofx,
                e_combined,
                total,
                separate_exchange_total,
                self.term_weights.mfx,
                self.term_weights.ofx,
                self.term_weights.combined_exchange
            );
        }
        Ok(total)
    }

    fn clear_transient_cache(&mut self) {
        self.next_fock_cache = None;
        self.exchange_generation_result = None;
        if let Some(kfock) = self.kfock_mut() {
            kfock.begin_overlap_run();
            // SCF entry and exit: release the Fock-build workspace.
            kfock.matrix_pool.clear();
        }
    }
}

fn add_scaled_kfock_hadamard_contribution(
    kfock: Option<&mut GxtbKfockDenseFock>,
    input: DenseFockInput<'_>,
    fock: &mut [Array2<Real>],
    scale: Real,
) -> Result<()> {
    let Some(kfock) = kfock else {
        if scale == 0.0 {
            return Ok(());
        }
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock Hadamard exchange needs recovered runtime state; got scale {scale}"
        )));
    };
    {
        kfock.refresh_live_shell_charge_source_from_input(input, scale != 0.0)?;
    }
    if scale == 0.0 {
        Ok(())
    } else {
        add_scaled_dense_fock_contribution(kfock, input, fock, scale)
    }
}

fn kfock_hadamard_energy(
    kfock: Option<&mut GxtbKfockDenseFock>,
    input: DenseFockInput<'_>,
    scale: Real,
) -> Result<Real> {
    let Some(kfock) = kfock else {
        if scale == 0.0 {
            return Ok(0.0);
        }
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock Hadamard exchange needs recovered runtime state; got scale {scale}"
        )));
    };
    {
        kfock.refresh_live_shell_charge_source_from_input(input, scale != 0.0)?;
    }
    if scale == 0.0 {
        Ok(0.0)
    } else {
        kfock.energy(input)
    }
}

fn add_scaled_dense_fock_contribution(
    contribution: &mut dyn DenseFockContribution,
    input: DenseFockInput<'_>,
    fock: &mut [Array2<Real>],
    scale: Real,
) -> Result<()> {
    if scale == 0.0 {
        return Ok(());
    }
    if scale == 1.0 {
        return contribution.add_fock(input, fock);
    }

    let mut delta = fock
        .iter()
        .map(|matrix| Array2::zeros(matrix.dim()))
        .collect::<Vec<_>>();
    contribution.add_fock(input, &mut delta)?;
    for spin in 0..input.nspin {
        fock[spin] += &(delta[spin].mapv(|value| scale * value));
    }
    Ok(())
}

pub(crate) fn validate_square_same_shape(
    label: &str,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<()> {
    let shape = overlap.dim();
    if shape.0 != shape.1 || density.dim() != shape || gamma.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "{label} needs square overlap/density/gamma matrices with same shape, got {:?}, {:?}, {:?}",
            overlap.dim(),
            density.dim(),
            gamma.dim()
        )));
    }
    Ok(())
}

pub(crate) fn validate_bocorr_pair_matrix(
    label: &str,
    matrix: ArrayView2<'_, Real>,
    nat: usize,
) -> Result<()> {
    if matrix.dim() != (nat, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO correction {label} must have shape ({nat}, {nat}), got {:?}",
            matrix.dim()
        )));
    }
    for ((iat, jat), value) in matrix.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB BO correction {label} ({iat},{jat}) must be finite, got {value}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_bocorr_atom_parameters(
    atom_parameters: &GxtbMfxAtomParameters,
) -> Result<()> {
    if atom_parameters.coefficient_scale().len() != atom_parameters.coefficient_radius().len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO correction atom parameter length mismatch: {} scales and {} radii",
            atom_parameters.coefficient_scale().len(),
            atom_parameters.coefficient_radius().len()
        )));
    }

    for (iat, (&scale, &radius)) in atom_parameters
        .coefficient_scale()
        .iter()
        .zip(atom_parameters.coefficient_radius())
        .enumerate()
    {
        if !scale.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB BO correction pa_fock_cscale atom {iat} must be finite, got {scale}"
            )));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB BO correction pa_fock_crad atom {iat} must be finite and positive, got {radius}"
            )));
        }
    }

    Ok(())
}

pub(crate) fn gxtb_fock_shell_scaling_by_atom_shell(
    basis: &BasisSet,
    table: &[Real],
    table_name: &str,
) -> Result<Array2<Real>> {
    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, table_name)?;
    let mut descriptor = Array2::zeros((max_shells, nat));
    for iat in 0..nat {
        let shell_start = basis.ish_at[iat];
        let shell_end = shell_start.checked_add(basis.nsh_at[iat]).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB {table_name} shell range for atom {iat} overflows"
            ))
        })?;
        if shell_end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB {table_name} shell range for atom {iat} ends at {shell_end}, beyond {} shells",
                basis.nsh
            )));
        }

        for (local_shell, ish) in (shell_start..shell_end).enumerate() {
            let angular = shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
            let value = table.get(angular).copied().ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB {table_name} table does not cover angular momentum l={angular}"
                ))
            })?;
            descriptor[[local_shell, iat]] = value;
        }
    }

    Ok(descriptor)
}

pub(crate) fn gxtb_fock_shell_hardness_tables(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<(Array2<Real>, Array2<Real>)> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "g-xTB onsite-FX slot 0x178 needs at least one atom".to_string(),
        ));
    }
    if structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX slot 0x178 needs {} elements, got {}",
            structure.natoms,
            structure.elements.len()
        )));
    }

    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, "slot 0x178")?;
    if nat != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX slot 0x178 basis has {nat} atoms, structure has {}",
            structure.natoms
        )));
    }

    let mut shell_hardness = Array2::zeros((max_shells, nat));
    let mut average_exponent = Array2::zeros((max_shells, nat));
    for atom in 0..nat {
        let z = structure.elements[atom].atomic_number() as usize;
        for local_shell in 0..basis.nsh_at[atom] {
            let hardness = gxtb_mfx_shell_hardness(z, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB onsite-FX slot 0x178 shell hardness table does not cover atom {atom} with Z={z}, local shell {local_shell}"
                ))
            })?;
            let xi = gxtb_mfx_average_exponent(z, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB onsite-FX slot 0x178 averaging-exponent table does not cover atom {atom} with Z={z}, local shell {local_shell}"
                ))
            })?;
            validate_positive_fock_hardness(hardness, "atom", atom, local_shell)?;
            validate_fock_average_exponent(xi, "atom", atom, local_shell)?;
            shell_hardness[[local_shell, atom]] = hardness;
            average_exponent[[local_shell, atom]] = xi;
        }
    }

    Ok((shell_hardness, average_exponent))
}

pub(crate) fn validate_gxtb_fock_atom_shell_descriptor(
    basis: &BasisSet,
    descriptor: ArrayView2<'_, Real>,
    label: &str,
) -> Result<(usize, usize)> {
    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, label)?;
    if descriptor.dim() != (max_shells, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} atom-shell descriptor must have shape ({max_shells}, {nat}), got {:?}",
            descriptor.dim()
        )));
    }
    Ok((max_shells, nat))
}

pub(crate) fn validate_gxtb_fock_onecenter_tensor_inputs(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<(usize, usize)> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "g-xTB one-center exchange slot 0x208 needs at least one atom".to_string(),
        ));
    }
    if structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB one-center exchange slot 0x208 needs {} elements, got {}",
            structure.natoms,
            structure.elements.len()
        )));
    }

    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, "slot 0x208")?;
    if nat != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB one-center exchange slot 0x208 basis has {nat} atoms, structure has {}",
            structure.natoms
        )));
    }
    for atom in 0..nat {
        let z = structure.elements[atom].atomic_number() as usize;
        if z == 0 || z > gxtb_onecxints_data::MAX_ELEM {
            return Err(Error::InvalidInput(format!(
                "g-xTB one-center exchange slot 0x208 table does not cover atom {atom} with Z={z}"
            )));
        }
        let shell_start = basis.ish_at[atom];
        for local_shell in 0..basis.nsh_at[atom] {
            let ish = shell_start + local_shell;
            let angular = shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
            if angular >= gxtb_onecxints_data::MAX_ANGULAR {
                return Err(Error::InvalidInput(format!(
                    "g-xTB one-center exchange slot 0x208 supports s/p/d/f shells; shell {ish} has l={angular}"
                )));
            }
        }
    }

    Ok((max_shells, nat))
}

pub(crate) fn validate_gxtb_fock_atom_shell_basis(
    basis: &BasisSet,
    label: &str,
) -> Result<(usize, usize)> {
    if basis.nsh_at.is_empty() {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} descriptor needs at least one atom"
        )));
    }
    if basis.nsh != basis.nao_sh.len()
        || basis.nsh != basis.iao_sh.len()
        || basis.nsh != basis.sh2at.len()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} descriptor basis shell mappings are inconsistent for {} shells",
            basis.nsh
        )));
    }
    if basis.nsh_at.len() != basis.ish_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} descriptor atom shell mappings differ: nsh_at={} ish_at={}",
            basis.nsh_at.len(),
            basis.ish_at.len()
        )));
    }

    let max_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    if max_shells == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} descriptor has no atom-local shells"
        )));
    }

    for iat in 0..basis.nsh_at.len() {
        let shell_start = basis.ish_at[iat];
        let shell_end = shell_start.checked_add(basis.nsh_at[iat]).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB {label} shell range for atom {iat} overflows"
            ))
        })?;
        if shell_end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB {label} shell range for atom {iat} ends at {shell_end}, beyond {} shells",
                basis.nsh
            )));
        }
        for ish in shell_start..shell_end {
            if basis.sh2at[ish] != iat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB {label} shell {ish} maps to atom {}, expected {iat}",
                    basis.sh2at[ish]
                )));
            }
        }
    }

    Ok((max_shells, basis.nsh_at.len()))
}

pub(crate) fn validate_nonnegative_fock_scale(
    value: Real,
    role: &str,
    atom: usize,
    local_shell: usize,
) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB Fock onsite-RI {role} scale for atom {atom} local shell {local_shell} must be finite and non-negative, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_positive_fock_hardness(
    value: Real,
    role: &str,
    atom: usize,
    local_shell: usize,
) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB Fock onsite-FX {role} shell hardness for atom {atom} local shell {local_shell} must be finite and positive, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_fock_average_exponent(
    value: Real,
    role: &str,
    atom: usize,
    local_shell: usize,
) -> Result<()> {
    if !value.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB Fock onsite-FX {role} averaging exponent for atom {atom} local shell {local_shell} must be finite, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn hadamard(lhs: ArrayView2<'_, Real>, rhs: ArrayView2<'_, Real>) -> Array2<Real> {
    debug_assert_eq!(lhs.dim(), rhs.dim());
    Array2::from_shape_fn(lhs.dim(), |index| lhs[index] * rhs[index])
}

pub(crate) fn validate_ofx_matrix_inputs(
    basis: &BasisSet,
    label: &str,
    dual_density: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
) -> Result<()> {
    let shape = (basis.nao, basis.nao);
    if basis.nao == 0 {
        return Err(Error::InvalidInput(format!(
            "{label} needs at least one AO"
        )));
    }
    if dual_density.dim() != shape || lambda.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "{label} needs AO matrices with shape {:?}, got {:?} and {:?}",
            shape,
            dual_density.dim(),
            lambda.dim()
        )));
    }
    if basis.ao2at.len() != basis.nao || basis.ao2sh.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "{label} basis AO mappings need {} entries, got ao2at={} and ao2sh={}",
            basis.nao,
            basis.ao2at.len(),
            basis.ao2sh.len()
        )));
    }
    if basis.nsh != basis.nao_sh.len()
        || basis.nsh != basis.iao_sh.len()
        || basis.nsh != basis.sh2at.len()
    {
        return Err(Error::InvalidInput(format!(
            "{label} basis shell mappings are inconsistent for {} shells",
            basis.nsh
        )));
    }
    if basis.nsh_at.len() != basis.ish_at.len() {
        return Err(Error::InvalidInput(format!(
            "{label} basis atom shell mappings differ: nsh_at={} ish_at={}",
            basis.nsh_at.len(),
            basis.ish_at.len()
        )));
    }
    for iat in 0..basis.nsh_at.len() {
        let shell_start = basis.ish_at[iat];
        let shell_end = shell_start.checked_add(basis.nsh_at[iat]).ok_or_else(|| {
            Error::InvalidInput(format!("{label} shell range for atom {iat} overflows"))
        })?;
        if shell_end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "{label} shell range for atom {iat} ends at {shell_end}, beyond {} shells",
                basis.nsh
            )));
        }
    }
    for ish in 0..basis.nsh {
        let ao_start = basis.iao_sh[ish];
        let ao_end = ao_start.checked_add(basis.nao_sh[ish]).ok_or_else(|| {
            Error::InvalidInput(format!("{label} AO range for shell {ish} overflows"))
        })?;
        if ao_end > basis.nao {
            return Err(Error::InvalidInput(format!(
                "{label} AO range for shell {ish} ends at {ao_end}, beyond {} AOs",
                basis.nao
            )));
        }
        shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
    }
    Ok(())
}

pub(crate) fn ofx_rotational_factor(angular: usize, lhs_ao: usize, rhs_ao: usize) -> Real {
    let degeneracy = (2 * angular + 1) as Real;
    let delta = if lhs_ao == rhs_ao { 1.0 } else { 0.0 };
    (degeneracy * delta - 1.0) / degeneracy
}

pub(crate) fn validate_gxtb_ofx_lambda_inputs(
    structure: &Structure,
    basis: &BasisSet,
    fock_exchange_fraction: Real,
) -> Result<()> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "g-xTB OFX Lambda builder needs at least one atom".to_string(),
        ));
    }
    if structure.elements.len() != structure.natoms || structure.positions.len() != structure.natoms
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB OFX Lambda structure atom count {} does not match elements {} and positions {}",
            structure.natoms,
            structure.elements.len(),
            structure.positions.len()
        )));
    }
    if !fock_exchange_fraction.is_finite()
        || fock_exchange_fraction < 0.0
        || fock_exchange_fraction > 1.0
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB OFX Lambda alpha must be finite and in [0, 1], got {fock_exchange_fraction}"
        )));
    }
    if basis.nao == 0 || basis.nsh == 0 {
        return Err(Error::InvalidInput(
            "g-xTB OFX Lambda builder needs non-empty AO and shell bases".to_string(),
        ));
    }
    if basis.nsh_at.len() != structure.natoms || basis.ish_at.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB OFX Lambda basis atom-shell mappings need {} atoms, got nsh_at={} and ish_at={}",
            structure.natoms,
            basis.nsh_at.len(),
            basis.ish_at.len()
        )));
    }
    if basis.ao2at.len() != basis.nao || basis.ao2sh.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB OFX Lambda basis AO mappings need {} entries, got ao2at={} and ao2sh={}",
            basis.nao,
            basis.ao2at.len(),
            basis.ao2sh.len()
        )));
    }
    if basis.nsh != basis.nao_sh.len()
        || basis.nsh != basis.iao_sh.len()
        || basis.nsh != basis.sh2at.len()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB OFX Lambda basis shell mappings are inconsistent for {} shells",
            basis.nsh
        )));
    }

    for (iat, element) in structure.elements.iter().enumerate() {
        let z = element.atomic_number() as usize;
        if z == 0 || z > gxtb_onecxints_data::MAX_ELEM {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX one-center exchange table does not cover atom {iat} with Z={z}"
            )));
        }

        let shell_start = basis.ish_at[iat];
        let shell_end = shell_start.checked_add(basis.nsh_at[iat]).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB OFX Lambda shell range for atom {iat} overflows"
            ))
        })?;
        if shell_end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda shell range for atom {iat} ends at {shell_end}, beyond {} shells",
                basis.nsh
            )));
        }
        for ish in shell_start..shell_end {
            if basis.sh2at[ish] != iat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB OFX Lambda shell {ish} belongs to atom {}, expected atom {iat}",
                    basis.sh2at[ish]
                )));
            }
        }
    }

    for ish in 0..basis.nsh {
        if basis.sh2at[ish] >= structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda shell {ish} maps to atom {}, beyond {} atoms",
                basis.sh2at[ish], structure.natoms
            )));
        }
        let angular = shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
        if angular >= gxtb_onecxints_data::MAX_ANGULAR {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX one-center exchange table supports s/p/d/f shells; shell {ish} has l={angular}"
            )));
        }

        let ao_start = basis.iao_sh[ish];
        let ao_end = ao_start.checked_add(basis.nao_sh[ish]).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB OFX Lambda AO range for shell {ish} overflows"
            ))
        })?;
        if ao_end > basis.nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda AO range for shell {ish} ends at {ao_end}, beyond {} AOs",
                basis.nao
            )));
        }
    }

    for iao in 0..basis.nao {
        if basis.ao2at[iao] >= structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda AO {iao} maps to atom {}, beyond {} atoms",
                basis.ao2at[iao], structure.natoms
            )));
        }
        if basis.ao2sh[iao] >= basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda AO {iao} maps to shell {}, beyond {} shells",
                basis.ao2sh[iao], basis.nsh
            )));
        }
    }

    Ok(())
}

pub(crate) fn validate_gxtb_mfx_gamma_inputs(
    structure: &Structure,
    basis: &BasisSet,
    reference_distances: ArrayView2<'_, Real>,
) -> Result<()> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "g-xTB MFX AO gamma needs at least one atom".to_string(),
        ));
    }
    if structure.elements.len() != structure.natoms || structure.positions.len() != structure.natoms
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX structure atom count {} does not match elements {} and positions {}",
            structure.natoms,
            structure.elements.len(),
            structure.positions.len()
        )));
    }
    if reference_distances.dim() != (structure.natoms, structure.natoms) {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX reference-distance matrix must be {}x{}, got {:?}",
            structure.natoms,
            structure.natoms,
            reference_distances.dim()
        )));
    }
    for ((iat, jat), &distance) in reference_distances.indexed_iter() {
        if !distance.is_finite() || distance < 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX reference distance ({iat},{jat}) must be finite and non-negative, got {distance}"
            )));
        }
    }
    if basis.nsh_at.len() != structure.natoms
        || basis.ish_at.len() != structure.natoms
        || basis.atom_types.len() != structure.natoms
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX basis atom mapping length does not match atom count {}",
            structure.natoms
        )));
    }
    if basis.nsh != basis.nsh_at.iter().sum::<usize>() {
        return Err(Error::InvalidInput(
            "g-xTB MFX basis shell count is inconsistent".to_string(),
        ));
    }
    if basis.nao != basis.nao_sh.iter().sum::<usize>() {
        return Err(Error::InvalidInput(
            "g-xTB MFX basis AO count is inconsistent".to_string(),
        ));
    }
    if basis.sh2at.len() != basis.nsh
        || basis.iao_sh.len() != basis.nsh
        || basis.nao_sh.len() != basis.nsh
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX basis shell mappings need {} entries",
            basis.nsh
        )));
    }
    if basis.ao2sh.len() != basis.nao || basis.ao2at.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX basis AO mappings need {} entries",
            basis.nao
        )));
    }
    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        let z0 = gxtb_mfx_element_index(z).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX parameters do not cover atomic number {z}"
            ))
        })?;
        let expected_shells = gxtb_xtb_param_data::NSHELL[z0];
        let actual_shells = basis.nsh_at[iat];
        if actual_shells != expected_shells {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX needs q-vSZP shell layout for atomic number {z}: expected {expected_shells} shells, got {actual_shells}"
            )));
        }
        let start = basis.ish_at[iat];
        let end = start.checked_add(actual_shells).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX shell range for atom {iat} overflows usize"
            ))
        })?;
        if end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX shell range for atom {iat} exceeds shell count {}",
                basis.nsh
            )));
        }
        for ish in start..end {
            if basis.sh2at[ish] != iat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX shell {ish} maps to atom {}, expected {iat}",
                    basis.sh2at[ish]
                )));
            }
            let ao_start = basis.iao_sh[ish];
            let ao_end = ao_start.checked_add(basis.nao_sh[ish]).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB MFX AO range for shell {ish} overflows usize"
                ))
            })?;
            if ao_end > basis.nao {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX AO range for shell {ish} exceeds AO count {}",
                    basis.nao
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn atom_distance(structure: &Structure, iat: usize, jat: usize) -> Result<Real> {
    if iat == jat {
        return Ok(0.0);
    }
    let ri = structure.positions[iat];
    let rj = structure.positions[jat];
    let dx = ri.x - rj.x;
    let dy = ri.y - rj.y;
    let dz = ri.z - rj.z;
    let distance = (dx * dx + dy * dy + dz * dz).sqrt();
    if !distance.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX atom-pair distance ({iat},{jat}) is not finite"
        )));
    }
    Ok(distance)
}
