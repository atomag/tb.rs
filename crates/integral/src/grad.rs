//! Geometric (nuclear-coordinate) first-derivative builders.
//!
//! These produce the **per-atom** first derivatives of the integral matrices /
//! tensors with respect to nuclear coordinates — the ingredients for energy
//! gradients (forces). Each derivative is assembled from shifted-angular-momentum
//! *value* integrals via the Gaussian center-derivative relation
//! ([`crate::engine::deriv`]); the recurrence engines are reused, not extended.
//! The density-fitting families get density-contracted gradients
//! ([`Basis::eri_3c_grad_contract`], [`Basis::eri_2c_grad_contract`]) via the
//! same zero-exponent unit-`s` dummy as the value builders in [`crate::df`] —
//! the dummy is the constant function `1`, so only the real centers are
//! differentiated (the dummy's center derivative is exactly zero and is never
//! evaluated).
//!
//! ## What "atom" means
//!
//! Derivatives are grouped by **distinct shell center** ([`Basis::atoms`], in
//! first-appearance order). Atom `c`'s gradient block is the sum of the
//! basis-function derivatives of every shell sitting on `c` (and, for the nuclear
//! attraction, the Hellmann–Feynman term of the charge on `c`).
//!
//! ## Convention
//!
//! [`Gradient1e`]/[`GradientEri`] hold `∂O/∂R_c` — the derivative of the integral
//! with respect to moving atom `c`. The full molecular sum `Σ_c ∂O/∂R_c` is zero
//! (translational invariance); see [`Gradient1e::max_translational_residual`].
//! The sign/center convention relating the center derivative to the bra-gradient
//! block is documented above.
//!
//! ## Angular-momentum limit
//!
//! The center-derivative raises the differentiated shell to `l + 1`, so gradients
//! require every shell to have `l ≤ MAX_L − 1` (the raised shell then stays
//! within the engines' validated `MAX_L`). Builders return
//! [`IntegralError::AngularMomentumTooHighForGradient`] otherwise.

mod exchange_force;
mod exchange_matrix;
mod nuclear_erfc;
mod ri_force;
pub use exchange_force::ExchangeGradientOutput;
pub(crate) use ri_force::axes as ri_kernel_axes;

use crate::engine::deriv::{accumulate_center_derivative, AxisDeriv};
use crate::engine::os::{self, Prim, Vec3, MAX_L};
use crate::engine::os_eri::{self, ShellRef};
use crate::engine::rys;
use crate::math::am::{cart_components, cart_index, n_cart};
use crate::spherical::shell_transform_ref;

use crate::df::unit_s;
use crate::hess::eri_ip1ip2_diagonal_bound;
use crate::integrals::{
    canonical_shell_pairs, check_erf_omega, effective_coeffs, shell_pair_bound,
    shell_pair_bounds_len_ok, to_func_1e, to_func_1e_components_into, to_func_eri, Engine,
    EriKernel,
};
use crate::shell::{Basis, Shell};
use crate::IntegralError;
use std::ops::Range;

/// Maximum shell angular momentum for which a gradient can be built. The
/// derivative raises the shell to `l + 1`, which must stay `≤ MAX_L`.
pub const MAX_GRAD_L: usize = MAX_L - 1;

/// Per-atom geometric gradient of a one-electron matrix.
///
/// Layout: dense row-major `f64`, shape `[natom, 3, nao, nao]`. Atom order is
/// [`Basis::atoms`]; axis order is `x, y, z`; the trailing `nao × nao` is the
/// usual one-electron matrix (same ordering/strides as the value builders, with
/// `nao = `[`Basis::nao`]). Use [`Gradient1e::block`] for one `(atom, axis)`
/// matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Gradient1e {
    natom: usize,
    nao: usize,
    data: Vec<f64>,
}

/// Per-atom geometric gradient of a rectangular one-electron matrix.
///
/// Layout: dense row-major `f64`, shape `[natom, 3, nrow, ncol]`. This is used
/// for projector-AO overlaps whose two basis dimensions differ.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientRect {
    natom: usize,
    nrow: usize,
    ncol: usize,
    data: Vec<f64>,
}

/// First nuclear derivatives needed by a density-fitted Coulomb Hessian.
///
/// `rhs` stores `d[(P|μν)D_μν]`, `metric_action` stores
/// `d(P|Q)c_Q`, and `projection` stores `d(μν|P)c_P`.  All three are
/// accumulated in one 3-center sweep plus one 2-center sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct RijFirstDerivative {
    natom: usize,
    naux: usize,
    rhs: Vec<f64>,
    metric_action: Vec<f64>,
    projection: Gradient1e,
}

impl RijFirstDerivative {
    #[must_use]
    pub fn natom(&self) -> usize {
        self.natom
    }

    #[must_use]
    pub fn naux(&self) -> usize {
        self.naux
    }

    /// One auxiliary-vector block for `(atom, axis)`.
    #[must_use]
    pub fn rhs_block(&self, atom: usize, axis: usize) -> &[f64] {
        let offset = (atom * 3 + axis) * self.naux;
        &self.rhs[offset..offset + self.naux]
    }

    /// One `dV c` auxiliary-vector block for `(atom, axis)`.
    #[must_use]
    pub fn metric_action_block(&self, atom: usize, axis: usize) -> &[f64] {
        let offset = (atom * 3 + axis) * self.naux;
        &self.metric_action[offset..offset + self.naux]
    }

    #[must_use]
    pub fn projection(&self) -> &Gradient1e {
        &self.projection
    }
}

impl Gradient1e {
    pub(crate) fn zeros(natom: usize, nao: usize) -> Self {
        Gradient1e {
            natom,
            nao,
            data: vec![0.0; natom * 3 * nao * nao],
        }
    }

    /// Number of atoms (distinct shell centers).
    #[must_use]
    pub fn natom(&self) -> usize {
        self.natom
    }

    /// Matrix dimension `nao`.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// The `nao × nao` derivative matrix `∂O/∂(R_atom)_axis` (row-major),
    /// `axis ∈ {0,1,2}` for `x,y,z`.
    #[must_use]
    pub fn block(&self, atom: usize, axis: usize) -> &[f64] {
        let nn = self.nao * self.nao;
        let off = (atom * 3 + axis) * nn;
        &self.data[off..off + nn]
    }

    pub(crate) fn block_mut(&mut self, atom: usize, axis: usize) -> &mut [f64] {
        let nn = self.nao * self.nao;
        let off = (atom * 3 + axis) * nn;
        &mut self.data[off..off + nn]
    }

    /// Largest `|Σ_atom ∂O/∂R_atom|` over all elements and axes — the
    /// translational-invariance residual, exactly zero in infinite precision.
    #[must_use]
    pub fn max_translational_residual(&self) -> f64 {
        let nn = self.nao * self.nao;
        let mut worst = 0.0_f64;
        for axis in 0..3 {
            for e in 0..nn {
                let mut s = 0.0;
                for c in 0..self.natom {
                    s += self.data[(c * 3 + axis) * nn + e];
                }
                worst = worst.max(s.abs());
            }
        }
        worst
    }
}

impl GradientRect {
    fn zeros(natom: usize, nrow: usize, ncol: usize) -> Self {
        Self {
            natom,
            nrow,
            ncol,
            data: vec![0.0; natom * 3 * nrow * ncol],
        }
    }

    #[must_use]
    pub fn natom(&self) -> usize {
        self.natom
    }

    #[must_use]
    pub fn nrow(&self) -> usize {
        self.nrow
    }

    #[must_use]
    pub fn ncol(&self) -> usize {
        self.ncol
    }

    #[must_use]
    pub fn block(&self, atom: usize, axis: usize) -> &[f64] {
        let block_len = self.nrow * self.ncol;
        let offset = (atom * 3 + axis) * block_len;
        &self.data[offset..offset + block_len]
    }

    fn block_mut(&mut self, atom: usize, axis: usize) -> &mut [f64] {
        let block_len = self.nrow * self.ncol;
        let offset = (atom * 3 + axis) * block_len;
        &mut self.data[offset..offset + block_len]
    }

    #[must_use]
    pub fn max_translational_residual(&self) -> f64 {
        let block_len = self.nrow * self.ncol;
        let mut worst = 0.0_f64;
        for axis in 0..3 {
            for element in 0..block_len {
                let residual = (0..self.natom)
                    .map(|atom| self.data[(atom * 3 + axis) * block_len + element])
                    .sum::<f64>();
                worst = worst.max(residual.abs());
            }
        }
        worst
    }
}

/// Three ordered AO matrices from PySCF's direct
/// `int2e_ip1`, `s2kl`, `lk->s1ij` Coulomb map.
///
/// Layout is component-major row-major `[3, nao, nao]`. Only the first AO
/// index is differentiated. Molecular force drivers recover the equivalent
/// second-index contribution by atom-slicing this matrix and multiplying by
/// two, as `pyscf.grad.rhf.grad_elec` does.
#[derive(Debug, Clone, PartialEq)]
pub struct BraGradient1e {
    nao: usize,
    data: Vec<f64>,
}

impl BraGradient1e {
    fn zeros(nao: usize) -> Self {
        Self {
            nao,
            data: vec![0.0; 3 * nao * nao],
        }
    }

    #[must_use]
    pub fn nao(&self) -> usize {
        self.nao
    }

    #[must_use]
    pub fn block(&self, axis: usize) -> &[f64] {
        let nn = self.nao * self.nao;
        &self.data[axis * nn..(axis + 1) * nn]
    }

    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn add_assign(&mut self, other: &Self) {
        assert_eq!(self.nao, other.nao);
        for (left, right) in self.data.iter_mut().zip(&other.data) {
            *left += right;
        }
    }
}

/// Work accounting for a screened direct `int2e_ip1` Coulomb map.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectJGradientStats {
    pub bra_pair_tasks: usize,
    pub bra_orientations: usize,
    pub shell_pair_products_total: usize,
    pub shell_pair_products_evaluated: usize,
    pub shell_pair_products_skipped_schwarz: usize,
    pub shell_pair_products_skipped_density: usize,
    pub tau: f64,
}

/// Work accounting for the scalar Coulomb energy-gradient path.
///
/// `master_recurrences` counts maximum-angular-momentum OS/HGP class builds.
/// Each build supplies derivatives on both bra centers and replaces one or
/// two shifted ERI builds in the PySCF-shaped map path.
///
/// Grouped plans leave their comparison-only work-model counters at zero.
/// The ungrouped scalar fallback retains its existing work accounting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectJEnergyGradientStats {
    /// Unique `(center, l, kind, exponent-list)` shell groups.
    pub generalized_shell_groups: usize,
    /// Canonical pairs of generalized shell groups.
    pub generalized_pair_tasks: usize,
    pub bra_pair_tasks: usize,
    pub shell_pair_products_total: usize,
    pub shell_pair_products_evaluated: usize,
    pub shell_pair_products_skipped_schwarz: usize,
    pub shell_pair_products_skipped_density: usize,
    pub master_recurrences: usize,
    pub master_recurrences_skipped_screening: usize,
    /// Primitive-quartet VRR passes executed by the fused kernel.
    pub primitive_quartet_recurrences: usize,
    pub primitive_quartet_recurrences_skipped_screening: usize,
    /// Unscreened recurrence count after canonical bra-pair fusion but before
    /// shells with identical exponents are grouped as general contractions.
    pub fused_canonical_recurrence_model: usize,
    /// Primitive-quartet version of `fused_canonical_recurrence_model`.
    pub fused_canonical_primitive_recurrence_model: usize,
    /// Unscreened shifted-shell recurrence count of the former ordered-bra
    /// map algorithm for the same shell layout.
    pub legacy_unscreened_recurrence_model: usize,
    /// Primitive-quartet version of `legacy_unscreened_recurrence_model`.
    pub legacy_unscreened_primitive_recurrence_model: usize,
    /// Diagnostic-only work-model vectors materialized by a grouped plan.
    pub diagnostic_work_model_vectors: usize,
    /// General-contraction channel terms the former hot accumulator would
    /// revisit for every terminal primitive-recurrence value.
    pub unaggregated_hot_channel_terms: usize,
    /// Channel terms evaluated once while constructing primitive/class weights.
    pub preaggregated_channel_terms: usize,
    /// Primitive/class weight terms loaded by the preaggregated hot accumulator.
    pub aggregated_hot_weight_terms: usize,
    /// Atom whose Coulomb gradient is reconstructed from translational
    /// invariance after omitting bra pairs wholly owned by that atom.
    pub translation_reference_atom: Option<usize>,
    pub bra_pair_tasks_skipped_translation: usize,
    pub shell_pair_products_skipped_translation: usize,
    pub master_recurrences_skipped_translation: usize,
    pub primitive_quartet_recurrences_skipped_translation: usize,
    pub tau: f64,
}

impl DirectJEnergyGradientStats {
    fn zeros(tau: f64) -> Self {
        Self {
            generalized_shell_groups: 0,
            generalized_pair_tasks: 0,
            bra_pair_tasks: 0,
            shell_pair_products_total: 0,
            shell_pair_products_evaluated: 0,
            shell_pair_products_skipped_schwarz: 0,
            shell_pair_products_skipped_density: 0,
            master_recurrences: 0,
            master_recurrences_skipped_screening: 0,
            primitive_quartet_recurrences: 0,
            primitive_quartet_recurrences_skipped_screening: 0,
            fused_canonical_recurrence_model: 0,
            fused_canonical_primitive_recurrence_model: 0,
            legacy_unscreened_recurrence_model: 0,
            legacy_unscreened_primitive_recurrence_model: 0,
            diagnostic_work_model_vectors: 0,
            unaggregated_hot_channel_terms: 0,
            preaggregated_channel_terms: 0,
            aggregated_hot_weight_terms: 0,
            translation_reference_atom: None,
            bra_pair_tasks_skipped_translation: 0,
            shell_pair_products_skipped_translation: 0,
            master_recurrences_skipped_translation: 0,
            primitive_quartet_recurrences_skipped_translation: 0,
            tau,
        }
    }

    fn add_assign(&mut self, other: Self) {
        debug_assert_eq!(self.tau, other.tau);
        self.generalized_shell_groups += other.generalized_shell_groups;
        self.generalized_pair_tasks += other.generalized_pair_tasks;
        self.bra_pair_tasks += other.bra_pair_tasks;
        self.shell_pair_products_total += other.shell_pair_products_total;
        self.shell_pair_products_evaluated += other.shell_pair_products_evaluated;
        self.shell_pair_products_skipped_schwarz += other.shell_pair_products_skipped_schwarz;
        self.shell_pair_products_skipped_density += other.shell_pair_products_skipped_density;
        self.master_recurrences += other.master_recurrences;
        self.master_recurrences_skipped_screening += other.master_recurrences_skipped_screening;
        self.primitive_quartet_recurrences += other.primitive_quartet_recurrences;
        self.primitive_quartet_recurrences_skipped_screening +=
            other.primitive_quartet_recurrences_skipped_screening;
        self.fused_canonical_recurrence_model += other.fused_canonical_recurrence_model;
        self.fused_canonical_primitive_recurrence_model +=
            other.fused_canonical_primitive_recurrence_model;
        self.legacy_unscreened_recurrence_model += other.legacy_unscreened_recurrence_model;
        self.legacy_unscreened_primitive_recurrence_model +=
            other.legacy_unscreened_primitive_recurrence_model;
        self.diagnostic_work_model_vectors += other.diagnostic_work_model_vectors;
        self.unaggregated_hot_channel_terms += other.unaggregated_hot_channel_terms;
        self.preaggregated_channel_terms += other.preaggregated_channel_terms;
        self.aggregated_hot_weight_terms += other.aggregated_hot_weight_terms;
        match (
            self.translation_reference_atom,
            other.translation_reference_atom,
        ) {
            (None, Some(atom)) => self.translation_reference_atom = Some(atom),
            (Some(left), Some(right)) => debug_assert_eq!(left, right),
            _ => {}
        }
        self.bra_pair_tasks_skipped_translation += other.bra_pair_tasks_skipped_translation;
        self.shell_pair_products_skipped_translation +=
            other.shell_pair_products_skipped_translation;
        self.master_recurrences_skipped_translation += other.master_recurrences_skipped_translation;
        self.primitive_quartet_recurrences_skipped_translation +=
            other.primitive_quartet_recurrences_skipped_translation;
    }
}

impl DirectJGradientStats {
    fn zeros(tau: f64) -> Self {
        Self {
            bra_pair_tasks: 0,
            bra_orientations: 0,
            shell_pair_products_total: 0,
            shell_pair_products_evaluated: 0,
            shell_pair_products_skipped_schwarz: 0,
            shell_pair_products_skipped_density: 0,
            tau,
        }
    }

    pub fn add_assign(&mut self, other: Self) {
        debug_assert_eq!(self.tau, other.tau);
        self.bra_pair_tasks += other.bra_pair_tasks;
        self.bra_orientations += other.bra_orientations;
        self.shell_pair_products_total += other.shell_pair_products_total;
        self.shell_pair_products_evaluated += other.shell_pair_products_evaluated;
        self.shell_pair_products_skipped_schwarz += other.shell_pair_products_skipped_schwarz;
        self.shell_pair_products_skipped_density += other.shell_pair_products_skipped_density;
    }
}

/// Immutable direct Coulomb-gradient plan translated from
/// `pyscf.grad.rhf::{_calc_q_cond,get_j}`.
pub struct DirectJGrad<'a> {
    basis: &'a Basis,
    schwarz: &'a [f64],
    tau: f64,
    nao: usize,
    offsets: Vec<usize>,
    pairs: Vec<(usize, usize)>,
    effective: Vec<Vec<f64>>,
    raised_effective: Vec<Vec<f64>>,
    derivative_schwarz: Vec<f64>,
    density_condition: Vec<f64>,
    ket_density: Vec<Vec<f64>>,
    plain_pair_data: Vec<os_eri::ShellPairData>,
    raised_pair_data: Vec<os_eri::ShellPairData>,
}

/// Worker-local direct-J state. Recurrence, shifted-integral, Cartesian
/// contraction, and transform buffers are retained across every assigned bra
/// pair.
pub struct DirectJGradWorker<'plan, 'basis> {
    plan: &'plan DirectJGrad<'basis>,
    output: BraGradient1e,
    stats: DirectJGradientStats,
    work: DirectJGradWork,
}

/// Reusable scalar direct-J gradient plan for generalized contractions.
///
/// Geometry, density transforms, and primitive/class weights are constructed
/// once. Worker-local recurrence scratch then evaluates independent canonical
/// generalized bra pairs without sharing mutable state.
pub struct DirectJEnergyGrad<'a> {
    basis: &'a Basis,
    effective: Vec<Vec<f64>>,
    pairs: Vec<DirectJGeneralizedPair>,
    base_stats: DirectJEnergyGradientStats,
    translation_reference: Option<usize>,
    tau: f64,
}

/// Worker-local scalar direct-J energy-gradient state.
pub struct DirectJEnergyGradWorker<'plan, 'basis> {
    plan: &'plan DirectJEnergyGrad<'basis>,
    gradient: Vec<[f64; 3]>,
    stats: DirectJEnergyGradientStats,
    scratch: os_eri::EriScratch,
}

#[derive(Default)]
struct DirectJGradWork {
    eri: os_eri::EriScratch,
    raised: Vec<f64>,
    lowered: Vec<f64>,
    derivative: Vec<f64>,
    bra_cart: Vec<f64>,
    transformed: Vec<f64>,
    transform_tmp: Vec<f64>,
}

/// Per-atom geometric gradient of the electron-repulsion tensor.
///
/// Layout: dense row-major `f64`, shape `[natom, 3, nao, nao, nao, nao]`. Atom
/// order is [`Basis::atoms`]; axis order is `x, y, z`; the trailing `nao⁴` is the
/// usual ERI tensor (same ordering/strides as [`Basis::eri`]). Use
/// [`GradientEri::block`] for one `(atom, axis)` tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientEri {
    natom: usize,
    nao: usize,
    data: Vec<f64>,
}

/// Call-lifetime RI-J three-center derivative plan.
///
/// The plan borrows the bases and AO density, while owning the transformed
/// auxiliary coefficients and primitive-pair data that are invariant across
/// canonical orbital-shell pairs. [`RijGrad::eval`] can evaluate disjoint pair
/// ranges independently for coarse parallel drivers.
pub struct RijGrad<'a> {
    main: &'a Basis,
    aux: &'a Basis,
    density: &'a [f64],
    nao: usize,
    natom: usize,
    shell_atom: Vec<usize>,
    aux_atom: Vec<usize>,
    offsets: Vec<usize>,
    shell_eff: Vec<Vec<f64>>,
    aux_eff: Vec<Vec<f64>>,
    dummies: Vec<Shell>,
    dummy_eff: Vec<Vec<f64>>,
    aux_cart: Vec<f64>,
    aux_cart_ranges: Vec<(usize, usize)>,
    aux_pairs: os_eri::PairStore,
    aux_groups: Vec<AuxGroup>,
    active_group_counts: Vec<u32>,
    pairs: Vec<RijGradPair>,
    full_pair_count: usize,
    active_aux_shell_triples: usize,
    full_auxiliary_cost: usize,
}

struct AuxGroup {
    shells: Vec<usize>,
}

struct RijGradPair {
    shells: [usize; 2],
    active_group_counts: Range<usize>,
    auxiliary_cost: usize,
}

#[derive(Default)]
struct RijWork {
    bra: os_eri::ShellPairData,
    batch: os_eri::EriBatch4Scratch,
    density: Vec<f64>,
    grouped_atoms: Vec<usize>,
    grouped_atom_slots: Vec<usize>,
    grouped_slot_active: Vec<bool>,
    grouped_values: Vec<f64>,
    grouped_ip_a: Vec<f64>,
    grouped_ip_b: Vec<f64>,
    derivative_weights: Vec<f64>,
    forces: Vec<[f64; 3]>,
}

/// One reusable RI-J derivative contraction state.
///
/// The immutable plan may create several workers for a bounded external
/// executor. Each worker retains its shell, quartet, and force buffers while
/// it evaluates dynamically assigned pair ranges.
pub struct RijGradWorker<'plan, 'basis> {
    plan: &'plan RijGrad<'basis>,
    work: RijWork,
}

/// Density-dependent work counts for a core-Hamiltonian gradient contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HcoreGradientScreeningStats {
    shell_pairs_total: usize,
    shell_pairs_evaluated: usize,
}

impl HcoreGradientScreeningStats {
    /// Number of canonical shell pairs before screening.
    #[must_use]
    pub fn shell_pairs_total(self) -> usize {
        self.shell_pairs_total
    }

    /// Number of canonical shell pairs sent to recurrence work.
    #[must_use]
    pub fn shell_pairs_evaluated(self) -> usize {
        self.shell_pairs_evaluated
    }
}

impl GradientEri {
    fn zeros(natom: usize, nao: usize) -> Self {
        let nao4 = nao * nao * nao * nao;
        GradientEri {
            natom,
            nao,
            data: vec![0.0; natom * 3 * nao4],
        }
    }

    /// Number of atoms (distinct shell centers).
    #[must_use]
    pub fn natom(&self) -> usize {
        self.natom
    }

    /// Tensor dimension `nao`.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// The `nao⁴` derivative tensor `∂(ij|kl)/∂(R_atom)_axis` (row-major),
    /// `axis ∈ {0,1,2}`.
    #[must_use]
    pub fn block(&self, atom: usize, axis: usize) -> &[f64] {
        let nn = self.nao.pow(4);
        let off = (atom * 3 + axis) * nn;
        &self.data[off..off + nn]
    }

    /// Largest `|Σ_atom ∂(ij|kl)/∂R_atom|` over all elements and axes — the
    /// translational-invariance residual.
    #[must_use]
    pub fn max_translational_residual(&self) -> f64 {
        let nn = self.nao.pow(4);
        let mut worst = 0.0_f64;
        for axis in 0..3 {
            for e in 0..nn {
                let mut s = 0.0;
                for c in 0..self.natom {
                    s += self.data[(c * 3 + axis) * nn + e];
                }
                worst = worst.max(s.abs());
            }
        }
        worst
    }
}

impl RijGrad<'_> {
    /// Number of active canonical orbital-shell pairs in this plan.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Whether this plan has no orbital-shell work.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Number of retained orbital-pair and auxiliary-shell triples.
    #[must_use]
    pub fn active_aux_shell_triples(&self) -> usize {
        self.active_aux_shell_triples
    }

    /// Number of prefix counts used to select active auxiliary shells.
    #[must_use]
    pub fn auxiliary_selection_entries(&self) -> usize {
        self.active_group_counts.len()
    }

    /// Number of triples before density-dependent screening.
    #[must_use]
    pub fn full_aux_shell_triples(&self) -> usize {
        self.full_pair_count.saturating_mul(self.aux.shells().len())
    }

    /// Estimated direct-contraction cost for each canonical orbital-shell pair.
    ///
    /// The cost includes orbital primitive work and retained auxiliary work.
    #[must_use]
    pub fn pair_costs(&self) -> Vec<usize> {
        let shells = self.main.shells();
        self.pairs
            .iter()
            .map(|pair| {
                let [si, sj] = pair.shells;
                let bra_cost = shells[si]
                    .n_cart()
                    .saturating_mul(shells[sj].n_cart())
                    .saturating_mul(shells[si].n_prim())
                    .saturating_mul(shells[sj].n_prim());
                bra_cost
                    .saturating_mul(pair.auxiliary_cost)
                    .div_ceil(self.full_auxiliary_cost.max(1))
                    .max(1)
            })
            .collect()
    }

    /// Upper bound for one worker's derivative-contraction buffers.
    ///
    /// The RI-J gradient contracts each derivative batch inside the OS/HGP
    /// engine. A worker retains one Cartesian density tile and one atom-force
    /// accumulator. This bound covers contraction outputs but excludes the
    /// recurrence's irreducible shell scratch.
    #[must_use]
    pub fn worker_materialized_batch_bytes_upper_bound(&self) -> usize {
        let shells = self.main.shells();
        let largest_main_pair = self
            .pairs
            .iter()
            .map(|pair| {
                let [i, j] = pair.shells;
                shells[i].n_cart().saturating_mul(shells[j].n_cart())
            })
            .max()
            .unwrap_or(0);
        let derivative_values = 4usize.saturating_mul(6);
        let density_values = largest_main_pair;
        let force_values = self.natom.saturating_mul(3);
        derivative_values
            .saturating_add(density_values)
            .saturating_add(force_values)
            .saturating_mul(std::mem::size_of::<f64>())
    }

    /// Conservative working-set allowance for one exact RI-J gradient worker.
    ///
    /// Unlike [`Self::worker_materialized_batch_bytes_upper_bound`], this
    /// includes the OS/HRR recurrence arena and primitive-pair storage. The
    /// bound uses the independent maxima of shell angular momentum and
    /// contraction depth, so it remains safe when those maxima occur on
    /// different shells. High-angular-momentum plans that leave the fused
    /// derivative envelope receive a deliberately large fallback allowance and
    /// therefore stay serial under the backend's default grant.
    #[must_use]
    pub fn worker_scratch_bytes_upper_bound(&self) -> usize {
        let max_main_l = self.main.shells().iter().map(Shell::l).max().unwrap_or(0);
        let max_aux_l = self.aux.shells().iter().map(Shell::l).max().unwrap_or(0);
        let max_main_primitives = self
            .main
            .shells()
            .iter()
            .map(Shell::n_prim)
            .max()
            .unwrap_or(0);
        let recurrence_bytes = os_eri::int3c2e_ip_batch4_contract6_scratch_bytes_upper_bound(
            max_main_l,
            max_aux_l,
            max_main_primitives.saturating_mul(max_main_primitives),
        );
        let grouped_class_values =
            self.natom
                .saturating_mul(3)
                .saturating_mul(os_eri::int3c2e_ip_contracted_class_len(
                    max_main_l, max_main_l,
                ));
        let grouped_index_bytes = self
            .natom
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<usize>());
        let grouped_active_bytes = self.natom.saturating_mul(std::mem::size_of::<bool>());
        recurrence_bytes
            .saturating_add(self.worker_materialized_batch_bytes_upper_bound())
            .saturating_add(grouped_class_values.saturating_mul(std::mem::size_of::<f64>()))
            .saturating_add(grouped_index_bytes)
            .saturating_add(grouped_active_bytes)
    }

    /// Evaluate a contiguous canonical-pair range into one atom-force array.
    ///
    /// The range must be within `0..self.len()`. Each call owns one reusable
    /// workspace, so disjoint calls may run concurrently against the immutable
    /// plan without sharing scratch memory.
    #[must_use]
    pub fn eval(&self, range: Range<usize>) -> Vec<[f64; 3]> {
        self.eval_ranges(std::iter::once(range))
    }

    /// Create one reusable worker-local RI-J contraction state.
    #[must_use]
    pub fn worker(&self) -> RijGradWorker<'_, '_> {
        let max_main_l = self.main.shells().iter().map(Shell::l).max().unwrap_or(0);
        let grouped_capacity = self
            .natom
            .saturating_mul(os_eri::int3c2e_ip_contracted_class_len(
                max_main_l, max_main_l,
            ));
        RijGradWorker {
            plan: self,
            work: RijWork {
                grouped_atoms: Vec::with_capacity(self.natom),
                grouped_atom_slots: vec![usize::MAX; self.natom],
                grouped_slot_active: Vec::with_capacity(self.natom),
                grouped_values: Vec::with_capacity(grouped_capacity),
                grouped_ip_a: Vec::with_capacity(grouped_capacity),
                grouped_ip_b: Vec::with_capacity(grouped_capacity),
                forces: vec![[0.0; 3]; self.natom],
                ..RijWork::default()
            },
        }
    }

    /// Evaluate several pair ranges with one reusable contraction workspace.
    ///
    /// A shared scheduler can supply ranges lazily, allowing one worker to
    /// pull more shell-pair work without rebuilding its shell and quartet
    /// buffers between ranges.
    #[must_use]
    pub fn eval_ranges<I>(&self, ranges: I) -> Vec<[f64; 3]>
    where
        I: IntoIterator<Item = Range<usize>>,
    {
        let mut worker = self.worker();
        for range in ranges {
            worker.eval(range);
        }
        worker.finish()
    }

    fn eval_ranges_into<I>(&self, ranges: I, work: &mut RijWork)
    where
        I: IntoIterator<Item = Range<usize>>,
    {
        let shells = self.main.shells();
        let aux_shells = self.aux.shells();

        for range in ranges {
            assert!(range.start <= range.end && range.end <= self.pairs.len());
            for pair in &self.pairs[range] {
                let [si, sj] = pair.shells;
                let sa = &shells[si];
                let sb = &shells[sj];
                let pair_scale = if si == sj { 1.0 } else { 2.0 };
                cart_density_into(
                    &mut work.density,
                    self.density,
                    self.nao,
                    [self.offsets[si], self.offsets[sj]],
                    sa,
                    sb,
                );
                let ra = shell_ref(sa, &self.shell_eff[si]);
                let rb = shell_ref(sb, &self.shell_eff[sj]);
                os_eri::rebuild_pair_data(&mut work.bra, ra, rb);
                let class_len = os_eri::int3c2e_ip_contracted_class_len(sa.l(), sb.l());
                let transposed = os_eri::int3c2e_ip_transposed_density_weights(
                    ra,
                    rb,
                    &work.density,
                    &mut work.derivative_weights,
                );
                work.grouped_atoms.clear();
                work.grouped_atom_slots.fill(usize::MAX);
                work.grouped_slot_active.clear();
                work.grouped_values.clear();
                work.grouped_ip_a.clear();
                work.grouped_ip_b.clear();
                let mut grouped_any = false;

                let group_counts = &self.active_group_counts[pair.active_group_counts.clone()];
                for (group, &active_count) in self.aux_groups.iter().zip(group_counts) {
                    let active_count = active_count as usize;
                    for chunk in group.shells[..active_count].chunks(4) {
                        let last = *chunk.last().expect("non-empty auxiliary chunk");
                        let batch_shells =
                            std::array::from_fn(|lane| chunk.get(lane).copied().unwrap_or(last));
                        let quartets = std::array::from_fn(|lane| {
                            let sp = batch_shells[lane];
                            [
                                ra,
                                rb,
                                shell_ref(&aux_shells[sp], &self.aux_eff[sp]),
                                shell_ref(&self.dummies[sp], &self.dummy_eff[sp]),
                            ]
                        });
                        let coefficient_views = batch_shells.map(|sp| {
                            let (start, end) = self.aux_cart_ranges[sp];
                            &self.aux_cart[start..end]
                        });
                        let mut target_offsets = [0usize; 4];
                        let mut needs = [[false; 3]; 4];
                        for lane in 0..chunk.len() {
                            let atom = self.aux_atom[batch_shells[lane]];
                            let slot = if work.grouped_atom_slots[atom] == usize::MAX {
                                let slot = work.grouped_atoms.len();
                                work.grouped_atoms.push(atom);
                                work.grouped_atom_slots[atom] = slot;
                                work.grouped_slot_active.push(false);
                                let values = (slot + 1).saturating_mul(class_len);
                                work.grouped_values.resize(values, 0.0);
                                work.grouped_ip_a.resize(values, 0.0);
                                work.grouped_ip_b.resize(values, 0.0);
                                slot
                            } else {
                                work.grouped_atom_slots[atom]
                            };
                            target_offsets[lane] = slot * class_len;
                            let atom_a = self.shell_atom[si];
                            let atom_b = self.shell_atom[sj];
                            let need_a = atom_a != atom;
                            let need_b = atom_b != atom;
                            needs[lane] = [
                                (need_a && sa.l() != 0) || (need_b && sb.l() != 0),
                                need_a,
                                need_b,
                            ];
                        }
                        let fused = os_eri::int3c2e_ip_batch4_accumulate_classes_cached(
                            &mut work.batch,
                            &quartets,
                            &work.bra,
                            &self.aux_pairs,
                            batch_shells,
                            coefficient_views,
                            chunk.len(),
                            needs,
                            target_offsets,
                            &mut work.grouped_values,
                            &mut work.grouped_ip_a,
                            &mut work.grouped_ip_b,
                        );
                        if fused {
                            for &target in &target_offsets[..chunk.len()] {
                                work.grouped_slot_active[target / class_len] = true;
                            }
                            grouped_any = true;
                            continue;
                        }

                        for lane in 0..chunk.len() {
                            let sp = batch_shells[lane];
                            let sx = &aux_shells[sp];
                            let n3 = [sa.n_cart(), sb.n_cart(), sx.n_cart()];
                            let (start, end) = self.aux_cart_ranges[sp];
                            let coefficients = &self.aux_cart[start..end];
                            let quartet = [sa, sb, sx, &self.dummies[sp]];
                            let values: [[f64; 3]; 2] = std::array::from_fn(|pos| {
                                let axes = quartet_grad_eri_pos(Engine::Auto, quartet, pos);
                                contract_3c_axes(&axes, &work.density, coefficients, n3)
                            });
                            let atoms =
                                [self.shell_atom[si], self.shell_atom[sj], self.aux_atom[sp]];
                            for pos in 0..2 {
                                for axis in 0..3 {
                                    work.forces[atoms[pos]][axis] += pair_scale * values[pos][axis];
                                }
                            }
                            for axis in 0..3 {
                                work.forces[atoms[2]][axis] -=
                                    pair_scale * (values[0][axis] + values[1][axis]);
                            }
                        }
                    }
                }

                if grouped_any {
                    for (slot, &aux_atom) in work.grouped_atoms.iter().enumerate() {
                        if !work.grouped_slot_active[slot] {
                            continue;
                        }
                        let start = slot * class_len;
                        let end = start + class_len;
                        let values = if transposed {
                            os_eri::int3c2e_ip_contract6_transposed(
                                &work.derivative_weights,
                                &work.grouped_values[start..end],
                                &work.grouped_ip_a[start..end],
                                &work.grouped_ip_b[start..end],
                            )
                        } else {
                            os_eri::int3c2e_ip_contract6_hrr_cached(
                                &mut work.batch,
                                ra,
                                rb,
                                &work.density,
                                &work.grouped_values[start..end],
                                &work.grouped_ip_a[start..end],
                                &work.grouped_ip_b[start..end],
                            )
                        }
                        .expect("grouped classes use a supported derivative envelope");
                        let atoms = [self.shell_atom[si], self.shell_atom[sj], aux_atom];
                        for pos in 0..2 {
                            for axis in 0..3 {
                                work.forces[atoms[pos]][axis] +=
                                    pair_scale * values[pos * 3 + axis];
                            }
                        }
                        for axis in 0..3 {
                            work.forces[atoms[2]][axis] -=
                                pair_scale * (values[axis] + values[3 + axis]);
                        }
                    }
                }
            }
        }
    }
}

impl RijGradWorker<'_, '_> {
    /// Add one canonical shell-pair range to this worker's force accumulator.
    pub fn eval(&mut self, range: Range<usize>) {
        self.plan
            .eval_ranges_into(std::iter::once(range), &mut self.work);
    }

    /// Return the accumulated per-atom Cartesian force contribution.
    #[must_use]
    pub fn finish(self) -> Vec<[f64; 3]> {
        self.work.forces
    }
}

/// `outer`/`inner` strides of index `pos` of a 4-index block with the given
/// per-index Cartesian dimensions.
fn eri_outer_inner(pos: usize, dims: [usize; 4]) -> (usize, usize) {
    match pos {
        0 => (1, dims[1] * dims[2] * dims[3]),
        1 => (dims[0], dims[2] * dims[3]),
        2 => (dims[0] * dims[1], dims[3]),
        _ => (dims[0] * dims[1] * dims[2], 1),
    }
}

/// `outer`/`inner` strides of index `pos` of a 2-index (bra=0, ket=1) block.
fn pair_outer_inner(pos: usize, na: usize, nb: usize) -> (usize, usize) {
    if pos == 0 {
        (1, nb)
    } else {
        (na, 1)
    }
}

impl Basis {
    /// Build PySCF's screened direct Coulomb-gradient map
    /// `int2e_ip1`, `s2kl`, `lk->s1ij`.
    ///
    /// `schwarz_bounds` is the cached ordinary ERI shell-pair bound returned by
    /// [`Basis::schwarz_bounds`]. The plan computes the derivative
    /// `int2e_ip1ip2` factors and `CVHFnr_dm_cond1` density maxima once, then
    /// exposes canonical bra-pair tasks to a caller-supplied worker scheduler.
    pub fn direct_j_grad<'a>(
        &'a self,
        density: &[f64],
        schwarz_bounds: &'a [f64],
        tau: f64,
    ) -> Result<DirectJGrad<'a>, IntegralError> {
        self.check_grad_l()?;
        let nao = self.nao();
        if density.len() != nao * nao {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao * nao,
                got: density.len(),
            });
        }
        let shells = self.shells();
        let nsh = shells.len();
        if !shell_pair_bounds_len_ok(schwarz_bounds, nsh) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nsh * nsh,
                got: schwarz_bounds.len(),
            });
        }
        let offsets = self.offsets();
        let pairs = canonical_shell_pairs(nsh);
        let effective = shells.iter().map(effective_coeffs).collect::<Vec<_>>();
        let raised_effective = shells
            .iter()
            .zip(&effective)
            .map(|(shell, coefficients)| {
                coefficients
                    .iter()
                    .zip(shell.exponents())
                    .map(|(coefficient, exponent)| coefficient * 2.0 * exponent)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        let derivative_schwarz = if tau > 0.0 {
            let mut bounds = Vec::with_capacity(nsh * nsh);
            for si in 0..nsh {
                for sj in 0..nsh {
                    bounds.push(eri_ip1ip2_diagonal_bound(&shells[si], &shells[sj]));
                }
            }
            bounds
        } else {
            vec![1.0; nsh * nsh]
        };
        let density_condition = shell_density_condition(density, nao, &offsets, shells);
        let ket_density = pairs
            .iter()
            .map(|&(sk, sl)| {
                cart_ket_density_s2(
                    density,
                    nao,
                    [offsets[sk], offsets[sl]],
                    &shells[sk],
                    &shells[sl],
                    sk != sl,
                )
            })
            .collect::<Vec<_>>();
        let mut plain_pair_data = Vec::with_capacity(nsh * nsh);
        let mut raised_pair_data = Vec::with_capacity(nsh * nsh);
        for si in 0..nsh {
            for sj in 0..nsh {
                plain_pair_data.push(os_eri::shell_pair_data(
                    shell_ref(&shells[si], &effective[si]),
                    shell_ref(&shells[sj], &effective[sj]),
                ));
                raised_pair_data.push(os_eri::shell_pair_data(
                    shell_ref(&shells[si], &raised_effective[si]),
                    shell_ref(&shells[sj], &effective[sj]),
                ));
            }
        }

        Ok(DirectJGrad {
            basis: self,
            schwarz: schwarz_bounds,
            tau,
            nao,
            offsets,
            pairs,
            effective,
            raised_effective,
            derivative_schwarz,
            density_condition,
            ket_density,
            plain_pair_data,
            raised_pair_data,
        })
    }

    /// Prepare the generalized-contraction scalar direct-J gradient for
    /// independent bra-pair evaluation.
    ///
    /// Returns `None` when the basis has no reusable generalized shell groups;
    /// callers should then use [`Basis::direct_j_energy_grad`].
    pub fn direct_j_energy_grad_plan(
        &self,
        density: &[f64],
        schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<Option<DirectJEnergyGrad<'_>>, IntegralError> {
        self.check_grad_l()?;
        let nao = self.nao();
        if density.len() != nao * nao {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao * nao,
                got: density.len(),
            });
        }
        let shells = self.shells();
        let nsh = shells.len();
        if !shell_pair_bounds_len_ok(schwarz_bounds, nsh) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nsh * nsh,
                got: schwarz_bounds.len(),
            });
        }
        let groups = direct_j_generalized_shell_groups(shells, &self.shell_atom());
        if groups.len() == nsh {
            return Ok(None);
        }
        self.direct_j_energy_grad_grouped_plan(density, &groups, schwarz_bounds, tau)
            .map(Some)
    }

    /// Exact scalar derivative of `0.5 * Tr[D J(D)]`.
    ///
    /// Unlike [`Basis::direct_j_grad`], this production-oriented entry does
    /// not materialize PySCF's intermediate `[3, nao, nao]` derivative-J map.
    /// Canonical bra pairs are evaluated once; a fused OS/HGP recurrence
    /// supplies derivatives on both bra centers, and both density contractions
    /// are completed while the Cartesian quartet is resident.
    pub fn direct_j_energy_grad(
        &self,
        density: &[f64],
        schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(Vec<[f64; 3]>, DirectJEnergyGradientStats), IntegralError> {
        self.check_grad_l()?;
        let nao = self.nao();
        if density.len() != nao * nao {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao * nao,
                got: density.len(),
            });
        }
        let shells = self.shells();
        let nsh = shells.len();
        let shell_atom = self.shell_atom();
        if !shell_pair_bounds_len_ok(schwarz_bounds, nsh) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nsh * nsh,
                got: schwarz_bounds.len(),
            });
        }
        let generalized_groups = direct_j_generalized_shell_groups(shells, &shell_atom);
        if generalized_groups.len() < nsh {
            let plan = self.direct_j_energy_grad_grouped_plan(
                density,
                &generalized_groups,
                schwarz_bounds,
                tau,
            )?;
            return Ok(plan.eval(0..plan.len()));
        }

        let offsets = self.offsets();
        let pairs = canonical_shell_pairs(nsh);
        let effective = shells.iter().map(effective_coeffs).collect::<Vec<_>>();
        let pair_data = pairs
            .iter()
            .map(|&(si, sj)| {
                os_eri::shell_pair_data(
                    shell_ref(&shells[si], &effective[si]),
                    shell_ref(&shells[sj], &effective[sj]),
                )
            })
            .collect::<Vec<_>>();
        // Model the former PySCF-shaped map traversal without running it.
        //
        // For each ordered bra pair `(i,j)`, the shifted-shell implementation
        // launched one raised recurrence and, when `l_i > 0`, a second lowered
        // recurrence.  Every ordered bra orientation traversed all canonical
        // ket pairs.  Primitive-pair survival is orientation independent, so
        // the canonical pair lists above also supply the ordered-pair lengths.
        let mut ordered_pair_lengths = vec![0_usize; nsh * nsh];
        let mut canonical_ket_primitive_pairs = 0_usize;
        for (pair_index, &(si, sj)) in pairs.iter().enumerate() {
            let len = pair_data[pair_index].len();
            ordered_pair_lengths[si * nsh + sj] = len;
            ordered_pair_lengths[sj * nsh + si] = len;
            canonical_ket_primitive_pairs += len;
        }
        let legacy_bra_recurrences = shells
            .iter()
            .map(|shell| nsh * (1 + usize::from(shell.l() > 0)))
            .sum::<usize>();
        let legacy_bra_primitive_pairs = shells
            .iter()
            .enumerate()
            .map(|(si, shell)| {
                let shifted_classes = 1 + usize::from(shell.l() > 0);
                (0..nsh)
                    .map(|sj| shifted_classes * ordered_pair_lengths[si * nsh + sj])
                    .sum::<usize>()
            })
            .sum::<usize>();
        let ket_density = pairs
            .iter()
            .map(|&(sk, sl)| {
                cart_ket_density_s2(
                    density,
                    nao,
                    [offsets[sk], offsets[sl]],
                    &shells[sk],
                    &shells[sl],
                    sk != sl,
                )
            })
            .collect::<Vec<_>>();
        let derivative_schwarz = if tau > 0.0 {
            let mut bounds = Vec::with_capacity(nsh * nsh);
            for si in 0..nsh {
                for sj in 0..nsh {
                    bounds.push(eri_ip1ip2_diagonal_bound(&shells[si], &shells[sj]));
                }
            }
            bounds
        } else {
            vec![1.0; nsh * nsh]
        };
        let density_condition = shell_density_condition(density, nao, &offsets, shells);

        let mut gradient = vec![[0.0; 3]; self.atoms().len()];
        let mut stats = DirectJEnergyGradientStats::zeros(tau);
        stats.generalized_shell_groups = nsh;
        stats.generalized_pair_tasks = pairs.len();
        stats.fused_canonical_recurrence_model = pairs.len() * pairs.len();
        stats.fused_canonical_primitive_recurrence_model =
            canonical_ket_primitive_pairs * canonical_ket_primitive_pairs;
        stats.legacy_unscreened_recurrence_model = legacy_bra_recurrences * pairs.len();
        stats.legacy_unscreened_primitive_recurrence_model =
            legacy_bra_primitive_pairs * canonical_ket_primitive_pairs;
        let mut scratch = os_eri::EriScratch::default();
        let mut derivative_a = Vec::new();
        let mut derivative_b = Vec::new();
        for (bra_pair, &(si, sj)) in pairs.iter().enumerate() {
            stats.bra_pair_tasks += 1;
            let sa = &shells[si];
            let sb = &shells[sj];
            let bra_ab =
                cart_pair_density_ordered(density, nao, [offsets[si], offsets[sj]], sa, sb, false);
            let bra_ba = (si != sj).then(|| {
                cart_pair_density_ordered(density, nao, [offsets[si], offsets[sj]], sa, sb, true)
            });
            let qij = if tau > 0.0 {
                derivative_schwarz[si * nsh + sj].max(derivative_schwarz[sj * nsh + si])
            } else {
                1.0
            };

            for (ket_pair, &(sk, sl)) in pairs.iter().enumerate() {
                stats.shell_pair_products_total += 1;
                let qijkl = qij * shell_pair_bound(schwarz_bounds, nsh, sk, sl);
                if tau > 0.0 && qijkl <= tau {
                    stats.shell_pair_products_skipped_schwarz += 1;
                    continue;
                }
                if tau > 0.0 && 2.0 * density_condition[sl * nsh + sk] <= tau / qijkl {
                    stats.shell_pair_products_skipped_density += 1;
                    continue;
                }

                let sc = &shells[sk];
                let sd = &shells[sl];
                let nblock = sa.n_cart() * sb.n_cart() * sc.n_cart() * sd.n_cart();
                derivative_a.resize(3 * nblock, 0.0);
                derivative_b.resize(3 * nblock, 0.0);
                let fused = os_eri::int2e_ip_ab_pairs_into_scratch(
                    &mut scratch,
                    shell_ref(sa, &effective[si]),
                    shell_ref(sb, &effective[sj]),
                    shell_ref(sc, &effective[sk]),
                    shell_ref(sd, &effective[sl]),
                    &pair_data[bra_pair],
                    &pair_data[ket_pair],
                    &mut derivative_a,
                    &mut derivative_b,
                );
                debug_assert!(
                    fused,
                    "gradient angular-momentum validation guarantees fused HGP coverage"
                );
                if !fused {
                    unreachable!("fused direct Coulomb gradient lacks a validated angular class");
                }
                stats.shell_pair_products_evaluated += 1;
                stats.master_recurrences += 1;
                stats.primitive_quartet_recurrences +=
                    pair_data[bra_pair].len() * pair_data[ket_pair].len();
                let dims = [sa.n_cart(), sb.n_cart(), sc.n_cart(), sd.n_cart()];
                let contracted_a =
                    contract_ip_energy_cart(&derivative_a, &bra_ab, &ket_density[ket_pair], dims);
                for axis in 0..3 {
                    gradient[shell_atom[si]][axis] += 2.0 * contracted_a[axis];
                }
                if let Some(bra_ba) = bra_ba.as_deref() {
                    let contracted_b = contract_ip_energy_cart(
                        &derivative_b,
                        bra_ba,
                        &ket_density[ket_pair],
                        dims,
                    );
                    for axis in 0..3 {
                        gradient[shell_atom[sj]][axis] += 2.0 * contracted_b[axis];
                    }
                }
            }
        }
        Ok((gradient, stats))
    }

    fn direct_j_energy_grad_grouped_plan<'a>(
        &'a self,
        density: &[f64],
        groups: &[Vec<usize>],
        schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<DirectJEnergyGrad<'a>, IntegralError> {
        let shells = self.shells();
        let nsh = shells.len();
        let nao = self.nao();
        let offsets = self.offsets();
        let shell_atom = self.shell_atom();
        let effective = shells.iter().map(effective_coeffs).collect::<Vec<_>>();
        let derivative_schwarz = if tau > 0.0 {
            let mut bounds = Vec::with_capacity(nsh * nsh);
            for si in 0..nsh {
                for sj in 0..nsh {
                    bounds.push(eri_ip1ip2_diagonal_bound(&shells[si], &shells[sj]));
                }
            }
            bounds
        } else {
            vec![1.0; nsh * nsh]
        };
        let density_condition = shell_density_condition(density, nao, &offsets, shells);

        let canonical_pair_count = nsh * (nsh + 1) / 2;

        let mut hrr_scratch = os_eri::EriBatch4Scratch::default();
        let mut grouped_pairs = Vec::new();
        for group_a in 0..groups.len() {
            for group_b in 0..=group_a {
                let members_a = &groups[group_a];
                let members_b = &groups[group_b];
                let representative_a = *members_a
                    .iter()
                    .max_by_key(|&&shell| shells[shell].l())
                    .expect("generalized shell groups are nonempty");
                let representative_b = *members_b
                    .iter()
                    .max_by_key(|&&shell| shells[shell].l())
                    .expect("generalized shell groups are nonempty");
                let max_a = direct_j_max_abs_coefficients(members_a, &effective);
                let max_b = direct_j_max_abs_coefficients(members_b, &effective);
                let geometry_pairs = os_eri::shell_pair_data(
                    ShellRef {
                        center: shells[representative_a].center(),
                        l: shells[representative_a].l(),
                        exps: shells[representative_a].exponents(),
                        coeffs: &max_a,
                    },
                    ShellRef {
                        center: shells[representative_b].center(),
                        l: shells[representative_b].l(),
                        exps: shells[representative_b].exponents(),
                        coeffs: &max_b,
                    },
                );

                let mut channels = Vec::new();
                if group_a == group_b {
                    for (member_a, &si) in members_a.iter().enumerate() {
                        for &sj in &members_b[..=member_a] {
                            channels.push(direct_j_generalized_channel(
                                density,
                                nao,
                                &offsets,
                                shells,
                                &effective,
                                si,
                                sj,
                                direct_j_channel_screening(
                                    si,
                                    sj,
                                    nsh,
                                    schwarz_bounds,
                                    &derivative_schwarz,
                                    &density_condition,
                                ),
                                &mut hrr_scratch,
                            ));
                        }
                    }
                } else {
                    for &si in members_a {
                        for &sj in members_b {
                            channels.push(direct_j_generalized_channel(
                                density,
                                nao,
                                &offsets,
                                shells,
                                &effective,
                                si,
                                sj,
                                direct_j_channel_screening(
                                    si,
                                    sj,
                                    nsh,
                                    schwarz_bounds,
                                    &derivative_schwarz,
                                    &density_condition,
                                ),
                                &mut hrr_scratch,
                            ));
                        }
                    }
                }
                grouped_pairs.push(direct_j_preaggregate_generalized_pair(
                    shells,
                    &shell_atom,
                    [representative_a, representative_b],
                    geometry_pairs,
                    channels,
                ));
            }
        }

        let mut stats = DirectJEnergyGradientStats::zeros(tau);
        stats.generalized_shell_groups = groups.len();
        stats.generalized_pair_tasks = grouped_pairs.len();
        stats.bra_pair_tasks = canonical_pair_count;
        if direct_j_diagnostics_enabled() {
            let (canonical_ket_primitive_pairs, legacy_bra_recurrences, legacy_bra_primitive_pairs) =
                direct_j_diagnostic_work_model(shells, &effective);
            stats.fused_canonical_recurrence_model = canonical_pair_count * canonical_pair_count;
            stats.fused_canonical_primitive_recurrence_model =
                canonical_ket_primitive_pairs * canonical_ket_primitive_pairs;
            stats.legacy_unscreened_recurrence_model =
                legacy_bra_recurrences * canonical_pair_count;
            stats.legacy_unscreened_primitive_recurrence_model =
                legacy_bra_primitive_pairs * canonical_ket_primitive_pairs;
            stats.diagnostic_work_model_vectors = 3;
        }
        stats.preaggregated_channel_terms = grouped_pairs
            .iter()
            .map(|pair| pair.preaggregated_channel_terms)
            .sum();
        let translation_reference =
            direct_j_translation_reference(self.atoms().len(), shells, &grouped_pairs);
        stats.translation_reference_atom = translation_reference;
        Ok(DirectJEnergyGrad {
            basis: self,
            effective,
            pairs: grouped_pairs,
            base_stats: stats,
            translation_reference,
            tau,
        })
    }
}

impl DirectJEnergyGrad<'_> {
    #[must_use]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Relative primitive/terminal costs for longest-first worker scheduling.
    #[must_use]
    pub fn pair_costs(&self) -> Vec<usize> {
        let shells = self.basis.shells();
        self.pairs
            .iter()
            .map(|bra| {
                let [si, sj] = bra.representative;
                let n_e = bra.a_weights.len() / (shells[si].n_prim() * shells[sj].n_prim() * 3);
                self.pairs.iter().fold(0_usize, |cost, ket| {
                    let [sk, sl] = ket.representative;
                    let n_f = ket.ket_weights.len() / (shells[sk].n_prim() * shells[sl].n_prim());
                    cost.saturating_add(
                        bra.geometry_pairs
                            .len()
                            .saturating_mul(ket.geometry_pairs.len())
                            .saturating_mul(n_e)
                            .saturating_mul(n_f),
                    )
                })
            })
            .collect()
    }

    #[must_use]
    pub fn worker(&self) -> DirectJEnergyGradWorker<'_, '_> {
        DirectJEnergyGradWorker {
            plan: self,
            gradient: vec![[0.0; 3]; self.basis.atoms().len()],
            stats: DirectJEnergyGradientStats::zeros(self.tau),
            scratch: os_eri::EriScratch::default(),
        }
    }

    #[must_use]
    pub fn eval(&self, range: Range<usize>) -> (Vec<[f64; 3]>, DirectJEnergyGradientStats) {
        let covers_all_tasks = range.start == 0 && range.end == self.pairs.len();
        let mut worker = self.worker();
        worker.eval(range);
        let partial = worker.finish();
        if covers_all_tasks {
            self.reduce(vec![partial])
        } else {
            partial
        }
    }

    /// Reduce a complete, nonoverlapping cover of worker-local ranges.
    ///
    /// Every task in `0..self.len()` must occur exactly once across
    /// `partials`. Only that complete cover makes the final translational
    /// reconstruction of the reference atom valid. Use the raw results from
    /// [`DirectJEnergyGrad::eval`] when inspecting a strict subrange.
    #[must_use]
    pub fn reduce(
        &self,
        partials: Vec<(Vec<[f64; 3]>, DirectJEnergyGradientStats)>,
    ) -> (Vec<[f64; 3]>, DirectJEnergyGradientStats) {
        let mut gradient = vec![[0.0; 3]; self.basis.atoms().len()];
        let mut stats = self.base_stats;
        for (partial_gradient, partial_stats) in partials {
            for (target, partial) in gradient.iter_mut().zip(partial_gradient) {
                for axis in 0..3 {
                    target[axis] += partial[axis];
                }
            }
            stats.add_assign(partial_stats);
        }
        if let Some(reference_atom) = self.translation_reference {
            for axis in 0..3 {
                gradient[reference_atom][axis] = -gradient
                    .iter()
                    .enumerate()
                    .filter(|&(atom, _)| atom != reference_atom)
                    .map(|(_, value)| value[axis])
                    .sum::<f64>();
            }
        }
        (gradient, stats)
    }
}

impl DirectJEnergyGradWorker<'_, '_> {
    pub fn eval(&mut self, range: Range<usize>) {
        assert!(range.start <= range.end && range.end <= self.plan.pairs.len());
        for bra_index in range {
            self.eval_pair(bra_index);
        }
    }

    fn eval_pair(&mut self, bra_index: usize) {
        let shells = self.plan.basis.shells();
        let bra_pair = &self.plan.pairs[bra_index];
        let [si, sj] = bra_pair.representative;
        let n_e = bra_pair.a_weights.len() / (shells[si].n_prim() * shells[sj].n_prim() * 3);
        if self
            .plan
            .translation_reference
            .is_some_and(|atom| bra_pair.atom == [atom, atom])
        {
            self.stats.bra_pair_tasks_skipped_translation += 1;
            for ket_pair in &self.plan.pairs {
                let [sk, sl] = ket_pair.representative;
                let logical_products = bra_pair.logical_channels * ket_pair.logical_channels;
                self.stats.shell_pair_products_total += logical_products;
                self.stats.shell_pair_products_skipped_translation += logical_products;
                self.stats.master_recurrences_skipped_translation += 1;
                let primitive_quartets =
                    bra_pair.geometry_pairs.len() * ket_pair.geometry_pairs.len();
                self.stats.primitive_quartet_recurrences_skipped_translation += primitive_quartets;
                let n_f = ket_pair.ket_weights.len() / (shells[sk].n_prim() * shells[sl].n_prim());
                let terminal_values = primitive_quartets * n_e * n_f;
                self.stats.unaggregated_hot_channel_terms += terminal_values
                    * (ket_pair.logical_channels
                        + bra_pair.logical_channels
                        + bra_pair.logical_b_channels);
            }
            return;
        }

        let bra_weights = os_eri::DirectJGroupedBraWeights {
            nprim_b: shells[sj].n_prim(),
            n_e,
            a: &bra_pair.a_weights,
            b: bra_pair.b_weights.as_deref(),
        };
        let mut contracted = [[0.0; 3]; 2];
        for ket_pair in &self.plan.pairs {
            let [sk, sl] = ket_pair.representative;
            if self.plan.tau > 0.0 {
                if let Some((schwarz_skips, density_skips)) =
                    direct_j_group_product_screening(bra_pair, ket_pair, self.plan.tau)
                {
                    let logical_products = bra_pair.logical_channels * ket_pair.logical_channels;
                    self.stats.shell_pair_products_total += logical_products;
                    self.stats.shell_pair_products_skipped_schwarz += schwarz_skips;
                    self.stats.shell_pair_products_skipped_density += density_skips;
                    self.stats.master_recurrences_skipped_screening += 1;
                    self.stats.primitive_quartet_recurrences_skipped_screening +=
                        bra_pair.geometry_pairs.len() * ket_pair.geometry_pairs.len();
                    continue;
                }
            }
            let ket_weights = os_eri::DirectJGroupedKetWeights {
                nprim_d: shells[sl].n_prim(),
                values: &ket_pair.ket_weights,
            };
            let fused = os_eri::int2e_ip_group_contract_energy_into_scratch(
                &mut self.scratch,
                shell_ref(&shells[si], &self.plan.effective[si]),
                shell_ref(&shells[sj], &self.plan.effective[sj]),
                shell_ref(&shells[sk], &self.plan.effective[sk]),
                shell_ref(&shells[sl], &self.plan.effective[sl]),
                &bra_pair.geometry_pairs,
                &ket_pair.geometry_pairs,
                bra_weights,
                ket_weights,
                &mut contracted,
            );
            debug_assert!(
                fused,
                "gradient angular-momentum validation guarantees grouped HGP coverage"
            );
            if !fused {
                unreachable!("grouped direct Coulomb gradient lacks a validated angular class");
            }
            self.stats.shell_pair_products_total +=
                bra_pair.logical_channels * ket_pair.logical_channels;
            self.stats.shell_pair_products_evaluated +=
                bra_pair.logical_channels * ket_pair.logical_channels;
            self.stats.master_recurrences += 1;
            let primitive_quartets = bra_pair.geometry_pairs.len() * ket_pair.geometry_pairs.len();
            self.stats.primitive_quartet_recurrences += primitive_quartets;
            let n_f = ket_pair.ket_weights.len() / (shells[sk].n_prim() * shells[sl].n_prim());
            let terminal_values = primitive_quartets * n_e * n_f;
            self.stats.unaggregated_hot_channel_terms += terminal_values
                * (ket_pair.logical_channels
                    + bra_pair.logical_channels
                    + bra_pair.logical_b_channels);
            let bra_centers = 1 + usize::from(bra_pair.b_weights.is_some());
            self.stats.aggregated_hot_weight_terms +=
                terminal_values + primitive_quartets * n_e * bra_centers;
            for axis in 0..3 {
                self.gradient[bra_pair.atom[0]][axis] += 2.0 * contracted[0][axis];
            }
            if bra_pair.b_weights.is_some() {
                for axis in 0..3 {
                    self.gradient[bra_pair.atom[1]][axis] += 2.0 * contracted[1][axis];
                }
            }
        }
    }

    #[must_use]
    pub fn finish(self) -> (Vec<[f64; 3]>, DirectJEnergyGradientStats) {
        (self.gradient, self.stats)
    }
}

impl DirectJGrad<'_> {
    #[must_use]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Relative canonical bra-pair costs for longest-first scheduling.
    #[must_use]
    pub fn pair_costs(&self) -> Vec<usize> {
        let shells = self.basis.shells();
        self.pairs
            .iter()
            .map(|&(si, sj)| {
                let orientations = if si == sj { 1 } else { 2 };
                orientations
                    * shells[si]
                        .n_cart()
                        .saturating_mul(shells[sj].n_cart())
                        .saturating_mul(shells[si].n_prim())
                        .saturating_mul(shells[sj].n_prim())
            })
            .collect()
    }

    #[must_use]
    pub fn worker(&self) -> DirectJGradWorker<'_, '_> {
        DirectJGradWorker {
            plan: self,
            output: BraGradient1e::zeros(self.nao),
            stats: DirectJGradientStats::zeros(self.tau),
            work: DirectJGradWork::default(),
        }
    }

    #[must_use]
    pub fn eval(&self, range: Range<usize>) -> (BraGradient1e, DirectJGradientStats) {
        let mut worker = self.worker();
        worker.eval(range);
        worker.finish()
    }

    fn eval_orientation(
        &self,
        si: usize,
        sj: usize,
        output: &mut BraGradient1e,
        stats: &mut DirectJGradientStats,
        work: &mut DirectJGradWork,
    ) {
        let shells = self.basis.shells();
        let nsh = shells.len();
        let sa = &shells[si];
        let sb = &shells[sj];
        let nbra = sa.n_cart() * sb.n_cart();
        work.bra_cart.resize(3 * nbra, 0.0);
        work.bra_cart.fill(0.0);
        let qij = self.derivative_schwarz[si * nsh + sj];

        for (ket_pair, &(sk, sl)) in self.pairs.iter().enumerate() {
            stats.shell_pair_products_total += 1;
            let qijkl = qij * shell_pair_bound(self.schwarz, nsh, sk, sl);
            if self.tau > 0.0 && qijkl <= self.tau {
                stats.shell_pair_products_skipped_schwarz += 1;
                continue;
            }
            if self.tau > 0.0 && 2.0 * self.density_condition[sl * nsh + sk] <= self.tau / qijkl {
                stats.shell_pair_products_skipped_density += 1;
                continue;
            }
            stats.shell_pair_products_evaluated += 1;
            direct_j_ip1_cart_into(self, [si, sj, sk, sl], work);
            contract_ip1_ket_cart(
                &work.derivative,
                &self.ket_density[ket_pair],
                [
                    sa.n_cart(),
                    sb.n_cart(),
                    shells[sk].n_cart(),
                    shells[sl].n_cart(),
                ],
                &mut work.bra_cart,
            );
        }

        let transformed_len = to_func_1e_components_into(
            &work.bra_cart,
            sa,
            sb,
            &mut work.transformed,
            &mut work.transform_tmp,
        );
        debug_assert_eq!(transformed_len, 3 * sa.n_func() * sb.n_func());
        let block_len = sa.n_func() * sb.n_func();
        let nn = self.nao * self.nao;
        for axis in 0..3 {
            let source = &work.transformed[axis * block_len..(axis + 1) * block_len];
            for a in 0..sa.n_func() {
                let destination = axis * nn + (self.offsets[si] + a) * self.nao + self.offsets[sj];
                let source = &source[a * sb.n_func()..(a + 1) * sb.n_func()];
                output.data[destination..destination + sb.n_func()].copy_from_slice(source);
            }
        }
    }
}

impl DirectJGradWorker<'_, '_> {
    pub fn eval(&mut self, range: Range<usize>) {
        assert!(range.start <= range.end && range.end <= self.plan.pairs.len());
        for &(si, sj) in &self.plan.pairs[range] {
            self.stats.bra_pair_tasks += 1;
            self.stats.bra_orientations += 1;
            self.plan
                .eval_orientation(si, sj, &mut self.output, &mut self.stats, &mut self.work);
            if si != sj {
                self.stats.bra_orientations += 1;
                self.plan.eval_orientation(
                    sj,
                    si,
                    &mut self.output,
                    &mut self.stats,
                    &mut self.work,
                );
            }
        }
    }

    #[must_use]
    pub fn finish(self) -> (BraGradient1e, DirectJGradientStats) {
        (self.output, self.stats)
    }
}

fn shell_density_condition(
    density: &[f64],
    nao: usize,
    offsets: &[usize],
    shells: &[Shell],
) -> Vec<f64> {
    let nsh = shells.len();
    let mut condition = vec![0.0; nsh * nsh];
    for si in 0..nsh {
        for sj in 0..nsh {
            let mut maximum = 0.0_f64;
            for i in 0..shells[si].n_func() {
                for j in 0..shells[sj].n_func() {
                    maximum = maximum.max(density[(offsets[si] + i) * nao + offsets[sj] + j].abs());
                }
            }
            condition[si * nsh + sj] = maximum;
        }
    }
    condition
}

fn shell_packed_density_maximum(
    density: &[f64],
    nao: usize,
    offsets: &[usize],
    shells: &[Shell],
    si: usize,
    sj: usize,
) -> f64 {
    let mut maximum = 0.0_f64;
    for i in 0..shells[si].n_func() {
        let j_end = if si == sj { i + 1 } else { shells[sj].n_func() };
        for j in 0..j_end {
            let row = offsets[si] + i;
            let column = offsets[sj] + j;
            let value = if row == column {
                density[row * nao + column].abs()
            } else {
                0.5 * (density[row * nao + column].abs() + density[column * nao + row].abs())
            };
            maximum = maximum.max(value);
        }
    }
    maximum
}

/// PySCF SCF value prescreen reused for derivative work compaction.
#[inline]
fn pyscf_gradient_vj_prescreen(q_product: f64, density_max: f64, tau: f64) -> bool {
    q_product > tau && 4.0 * q_product * density_max > tau
}

fn cart_ket_density_s2(
    density: &[f64],
    nao: usize,
    offsets: [usize; 2],
    sk: &Shell,
    sl: &Shell,
    off_diagonal_shells: bool,
) -> Vec<f64> {
    let nk = sk.n_cart();
    let nl = sl.n_cart();
    let tk = shell_transform_ref(sk);
    let tl = shell_transform_ref(sl);
    let mut cart = vec![0.0; nk * nl];
    for k in 0..sk.n_func() {
        for l in 0..sl.n_func() {
            let mut value = density[(offsets[1] + l) * nao + offsets[0] + k];
            if off_diagonal_shells {
                value += density[(offsets[0] + k) * nao + offsets[1] + l];
            }
            for kc in 0..nk {
                let ck = tk.map_or((k == kc) as u8 as f64, |matrix| matrix[k * nk + kc]);
                if ck == 0.0 {
                    continue;
                }
                for lc in 0..nl {
                    let cl = tl.map_or((l == lc) as u8 as f64, |matrix| matrix[l * nl + lc]);
                    cart[kc * nl + lc] += ck * cl * value;
                }
            }
        }
    }
    cart
}

/// Transform one ordered AO density shell block to Cartesian functions.
///
/// When `transpose` is set, the source is `D[B,A]` but the returned Cartesian
/// block remains in `[A,B]` index order.  Canonical bra pairs use the ordinary
/// block for the A derivative and this transposed block for the B derivative.
fn cart_pair_density_ordered(
    density: &[f64],
    nao: usize,
    offsets: [usize; 2],
    sa: &Shell,
    sb: &Shell,
    transpose: bool,
) -> Vec<f64> {
    let na = sa.n_cart();
    let nb = sb.n_cart();
    let ta = shell_transform_ref(sa);
    let tb = shell_transform_ref(sb);
    let mut cart = vec![0.0; na * nb];
    for a in 0..sa.n_func() {
        for b in 0..sb.n_func() {
            let value = if transpose {
                density[(offsets[1] + b) * nao + offsets[0] + a]
            } else {
                density[(offsets[0] + a) * nao + offsets[1] + b]
            };
            for ac in 0..na {
                let ca = ta.map_or((a == ac) as u8 as f64, |matrix| matrix[a * na + ac]);
                if ca == 0.0 {
                    continue;
                }
                for bc in 0..nb {
                    let cb = tb.map_or((b == bc) as u8 as f64, |matrix| matrix[b * nb + bc]);
                    cart[ac * nb + bc] += ca * cb * value;
                }
            }
        }
    }
    cart
}

struct DirectJDerivativeHrrWeights {
    raised: Vec<f64>,
    lowered: Option<Vec<f64>>,
}

struct DirectJGeneralizedChannel {
    pair_coefficients: Vec<f64>,
    ket_class_weights: Vec<f64>,
    a_weights: DirectJDerivativeHrrWeights,
    b_weights: Option<DirectJDerivativeHrrWeights>,
    screening: DirectJChannelScreening,
}

#[derive(Clone, Copy)]
struct DirectJChannelScreening {
    derivative_bound: f64,
    coulomb_bound: f64,
    density_condition: f64,
}

struct DirectJGeneralizedPair {
    representative: [usize; 2],
    geometry_pairs: os_eri::ShellPairData,
    atom: [usize; 2],
    logical_channels: usize,
    logical_b_channels: usize,
    ket_weights: Vec<f64>,
    a_weights: Vec<f64>,
    b_weights: Option<Vec<f64>>,
    screening: Vec<DirectJChannelScreening>,
    preaggregated_channel_terms: usize,
}

fn direct_j_diagnostics_enabled() -> bool {
    false
}

/// Count the former ordered-bra traversal for opt-in comparison diagnostics.
///
/// This intentionally recreates the ordinary shell-pair and ordered-pair
/// vectors. The grouped production plan must not call it unless diagnostics
/// have been explicitly requested.
fn direct_j_diagnostic_work_model(
    shells: &[Shell],
    effective: &[Vec<f64>],
) -> (usize, usize, usize) {
    let nsh = shells.len();
    let shell_pairs = canonical_shell_pairs(nsh);
    let ordinary_pair_data = shell_pairs
        .iter()
        .map(|&(si, sj)| {
            os_eri::shell_pair_data(
                shell_ref(&shells[si], &effective[si]),
                shell_ref(&shells[sj], &effective[sj]),
            )
        })
        .collect::<Vec<_>>();
    let mut ordered_pair_lengths = vec![0_usize; nsh * nsh];
    let mut canonical_ket_primitive_pairs = 0_usize;
    for (pair_index, &(si, sj)) in shell_pairs.iter().enumerate() {
        let len = ordinary_pair_data[pair_index].len();
        ordered_pair_lengths[si * nsh + sj] = len;
        ordered_pair_lengths[sj * nsh + si] = len;
        canonical_ket_primitive_pairs += len;
    }
    let legacy_bra_recurrences = shells
        .iter()
        .map(|shell| nsh * (1 + usize::from(shell.l() > 0)))
        .sum();
    let legacy_bra_primitive_pairs = shells
        .iter()
        .enumerate()
        .map(|(si, shell)| {
            let shifted_classes = 1 + usize::from(shell.l() > 0);
            (0..nsh)
                .map(|sj| shifted_classes * ordered_pair_lengths[si * nsh + sj])
                .sum::<usize>()
        })
        .sum();
    (
        canonical_ket_primitive_pairs,
        legacy_bra_recurrences,
        legacy_bra_primitive_pairs,
    )
}

fn direct_j_channel_screening(
    si: usize,
    sj: usize,
    nsh: usize,
    schwarz_bounds: &[f64],
    derivative_schwarz: &[f64],
    density_condition: &[f64],
) -> DirectJChannelScreening {
    DirectJChannelScreening {
        derivative_bound: derivative_schwarz[si * nsh + sj].max(derivative_schwarz[sj * nsh + si]),
        coulomb_bound: shell_pair_bound(schwarz_bounds, nsh, si, sj),
        density_condition: density_condition[si * nsh + sj].max(density_condition[sj * nsh + si]),
    }
}

/// Return logical skip counts only when every channel product in the grouped
/// recurrence is screened. Mixed retained/screened groups stay intact, so the
/// preaggregated contraction remains exactly the unscreened linear
/// combination.
fn direct_j_group_product_screening(
    bra: &DirectJGeneralizedPair,
    ket: &DirectJGeneralizedPair,
    tau: f64,
) -> Option<(usize, usize)> {
    let mut schwarz_skips = 0;
    let mut density_skips = 0;
    for bra_channel in &bra.screening {
        for ket_channel in &ket.screening {
            let q = bra_channel.derivative_bound * ket_channel.coulomb_bound;
            if q <= tau {
                schwarz_skips += 1;
            } else if 2.0 * ket_channel.density_condition <= tau / q {
                density_skips += 1;
            } else {
                return None;
            }
        }
    }
    Some((schwarz_skips, density_skips))
}

fn direct_j_translation_reference(
    atom_count: usize,
    shells: &[Shell],
    pairs: &[DirectJGeneralizedPair],
) -> Option<usize> {
    if atom_count == 0 {
        return None;
    }
    let ket_work = pairs
        .iter()
        .map(|pair| {
            let [sk, sl] = pair.representative;
            let n_f = pair.ket_weights.len() / (shells[sk].n_prim() * shells[sl].n_prim());
            pair.geometry_pairs.len() * n_f
        })
        .sum::<usize>();
    let mut avoided_work = vec![0_usize; atom_count];
    for pair in pairs {
        if pair.atom[0] != pair.atom[1] {
            continue;
        }
        let [si, sj] = pair.representative;
        let n_e = pair.a_weights.len() / (shells[si].n_prim() * shells[sj].n_prim() * 3);
        avoided_work[pair.atom[0]] =
            avoided_work[pair.atom[0]].saturating_add(pair.geometry_pairs.len() * n_e * ket_work);
    }
    avoided_work
        .iter()
        .enumerate()
        .max_by_key(|&(atom, &work)| (work, std::cmp::Reverse(atom)))
        .map(|(atom, _)| atom)
}

fn direct_j_generalized_shell_groups(shells: &[Shell], shell_atom: &[usize]) -> Vec<Vec<usize>> {
    debug_assert_eq!(shells.len(), shell_atom.len());
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (shell_index, shell) in shells.iter().enumerate() {
        if let Some(group) = groups.iter_mut().find(|group| {
            let representative_index = group[0];
            let representative = &shells[representative_index];
            shell_atom[representative_index] == shell_atom[shell_index]
                && representative.kind() == shell.kind()
                && representative.exponents() == shell.exponents()
        }) {
            group.push(shell_index);
        } else {
            groups.push(vec![shell_index]);
        }
    }
    groups
}

fn direct_j_max_abs_coefficients(members: &[usize], effective: &[Vec<f64>]) -> Vec<f64> {
    let nprim = effective[members[0]].len();
    (0..nprim)
        .map(|primitive| {
            members
                .iter()
                .map(|&shell| effective[shell][primitive].abs())
                .fold(0.0_f64, f64::max)
        })
        .collect()
}

fn direct_j_pair_coefficients(left: &[f64], right: &[f64]) -> Vec<f64> {
    let mut coefficients = Vec::with_capacity(left.len() * right.len());
    for &left_coefficient in left {
        for &right_coefficient in right {
            coefficients.push(left_coefficient * right_coefficient);
        }
    }
    coefficients
}

#[inline]
fn direct_j_cumulative_cart_count(lmax: usize) -> usize {
    (lmax + 1) * (lmax + 2) * (lmax + 3) / 6
}

#[allow(clippy::too_many_arguments)]
fn direct_j_generalized_channel(
    density: &[f64],
    nao: usize,
    offsets: &[usize],
    shells: &[Shell],
    effective: &[Vec<f64>],
    si: usize,
    sj: usize,
    screening: DirectJChannelScreening,
    hrr_scratch: &mut os_eri::EriBatch4Scratch,
) -> DirectJGeneralizedChannel {
    let sa = &shells[si];
    let sb = &shells[sj];
    let pair_coefficients = direct_j_pair_coefficients(&effective[si], &effective[sj]);
    let ket_density =
        cart_ket_density_s2(density, nao, [offsets[si], offsets[sj]], sa, sb, si != sj);
    let mut ket_class_weights = Vec::new();
    let transformed = os_eri::int3c2e_bra_hrr_density_weights(
        hrr_scratch,
        shell_ref(sa, &effective[si]),
        shell_ref(sb, &effective[sj]),
        &ket_density,
        1,
        &mut ket_class_weights,
    );
    debug_assert!(transformed);
    if !transformed {
        unreachable!("grouped direct Coulomb ket transpose-HRR lacks a validated class");
    }

    let bra_ab = cart_pair_density_ordered(density, nao, [offsets[si], offsets[sj]], sa, sb, false);
    let a_weights = direct_j_derivative_hrr_weights(
        hrr_scratch,
        sa,
        sb,
        &effective[si],
        &effective[sj],
        &bra_ab,
        0,
    );
    let b_weights = (si != sj).then(|| {
        let bra_ba =
            cart_pair_density_ordered(density, nao, [offsets[si], offsets[sj]], sa, sb, true);
        direct_j_derivative_hrr_weights(
            hrr_scratch,
            sa,
            sb,
            &effective[si],
            &effective[sj],
            &bra_ba,
            1,
        )
    });
    DirectJGeneralizedChannel {
        pair_coefficients,
        ket_class_weights,
        a_weights,
        b_weights,
        screening,
    }
}

fn direct_j_preaggregate_generalized_pair(
    shells: &[Shell],
    shell_atom: &[usize],
    representative: [usize; 2],
    geometry_pairs: os_eri::ShellPairData,
    channels: Vec<DirectJGeneralizedChannel>,
) -> DirectJGeneralizedPair {
    let [si, sj] = representative;
    let nprim_a = shells[si].n_prim();
    let nprim_b = shells[sj].n_prim();
    let primitive_pairs = nprim_a * nprim_b;
    let n_e = direct_j_cumulative_cart_count(shells[si].l() + shells[sj].l() + 1);
    let n_f = direct_j_cumulative_cart_count(shells[si].l() + shells[sj].l());
    let logical_channels = channels.len();
    let logical_b_channels = channels
        .iter()
        .filter(|channel| channel.b_weights.is_some())
        .count();
    let screening = channels
        .iter()
        .map(|channel| channel.screening)
        .collect::<Vec<_>>();
    let mut ket_weights = vec![0.0; primitive_pairs * n_f];
    let mut a_weights = vec![0.0; primitive_pairs * n_e * 3];
    let mut b_weights = (logical_b_channels > 0).then(|| vec![0.0; primitive_pairs * n_e * 3]);
    let mut preaggregated_channel_terms = 0_usize;

    for channel in channels {
        debug_assert_eq!(channel.pair_coefficients.len(), primitive_pairs);
        let channel_n_f = channel.ket_class_weights.len();
        let channel_n_e = channel.a_weights.raised.len() / 3;
        debug_assert!(channel_n_f <= n_f);
        debug_assert!(channel_n_e <= n_e);
        debug_assert_eq!(channel.a_weights.raised.len(), 3 * channel_n_e);
        preaggregated_channel_terms = preaggregated_channel_terms
            .saturating_add(primitive_pairs * (channel_n_f + channel_n_e))
            .saturating_add(
                usize::from(channel.b_weights.is_some()) * primitive_pairs * channel_n_e,
            );
        for primitive_pair in 0..primitive_pairs {
            let coefficient = channel.pair_coefficients[primitive_pair];
            if coefficient == 0.0 {
                continue;
            }
            for class in 0..channel_n_f {
                ket_weights[primitive_pair * n_f + class] +=
                    coefficient * channel.ket_class_weights[class];
            }

            let primitive_a = primitive_pair / nprim_b;
            let primitive_b = primitive_pair - primitive_a * nprim_b;
            let exponent_a = shells[si].exponents()[primitive_a];
            let exponent_b = shells[sj].exponents()[primitive_b];
            for class in 0..channel_n_e {
                let offset = (primitive_pair * n_e + class) * 3;
                let class_offset = class * 3;
                for axis in 0..3 {
                    let lowered = channel
                        .a_weights
                        .lowered
                        .as_ref()
                        .and_then(|weights| weights.get(class_offset + axis))
                        .copied()
                        .unwrap_or(0.0);
                    a_weights[offset + axis] += coefficient
                        * (2.0 * exponent_a * channel.a_weights.raised[class_offset + axis]
                            + lowered);
                }
                if let (Some(channel_b), Some(total_b)) =
                    (channel.b_weights.as_ref(), b_weights.as_mut())
                {
                    for axis in 0..3 {
                        let lowered = channel_b
                            .lowered
                            .as_ref()
                            .and_then(|weights| weights.get(class_offset + axis))
                            .copied()
                            .unwrap_or(0.0);
                        total_b[offset + axis] += coefficient
                            * (2.0 * exponent_b * channel_b.raised[class_offset + axis] + lowered);
                    }
                }
            }
        }
    }

    DirectJGeneralizedPair {
        representative,
        geometry_pairs,
        atom: [shell_atom[si], shell_atom[sj]],
        logical_channels,
        logical_b_channels,
        ket_weights,
        a_weights,
        b_weights,
        screening,
        preaggregated_channel_terms,
    }
}

/// Apply the transpose of derivative extraction and HRR once per segmented
/// contraction channel. The resulting class weights are reused for every ket
/// group in the direct-J sweep.
fn direct_j_derivative_hrr_weights(
    scratch: &mut os_eri::EriBatch4Scratch,
    sa: &Shell,
    sb: &Shell,
    effective_a: &[f64],
    effective_b: &[f64],
    density: &[f64],
    position: usize,
) -> DirectJDerivativeHrrWeights {
    debug_assert!(position < 2);
    let la = sa.l();
    let lb = sb.l();
    let na = sa.n_cart();
    let nb = sb.n_cart();
    debug_assert_eq!(density.len(), na * nb);
    let components_a = cart_components(la);
    let components_b = cart_components(lb);
    let l = if position == 0 { la } else { lb };

    let raised_na = if position == 0 { n_cart(la + 1) } else { na };
    let raised_nb = if position == 1 { n_cart(lb + 1) } else { nb };
    let mut raised_density = vec![0.0; raised_na * raised_nb * 3];
    for (ia, &component_a) in components_a.iter().enumerate() {
        for (ib, &component_b) in components_b.iter().enumerate() {
            let value = density[ia * nb + ib];
            for axis in 0..3 {
                let (shifted_a, shifted_b) = if position == 0 {
                    let mut shifted = component_a;
                    shifted[axis] += 1;
                    (cart_index(shifted), ib)
                } else {
                    let mut shifted = component_b;
                    shifted[axis] += 1;
                    (ia, cart_index(shifted))
                };
                raised_density[(shifted_a * raised_nb + shifted_b) * 3 + axis] += value;
            }
        }
    }
    let raised_a = ShellRef {
        center: sa.center(),
        l: la + usize::from(position == 0),
        exps: sa.exponents(),
        coeffs: effective_a,
    };
    let raised_b = ShellRef {
        center: sb.center(),
        l: lb + usize::from(position == 1),
        exps: sb.exponents(),
        coeffs: effective_b,
    };
    let mut raised = Vec::new();
    let transformed = os_eri::int3c2e_bra_hrr_density_weights(
        scratch,
        raised_a,
        raised_b,
        &raised_density,
        3,
        &mut raised,
    );
    debug_assert!(transformed);
    if !transformed {
        unreachable!("grouped direct Coulomb raised transpose-HRR lacks a validated class");
    }

    let lowered = (l > 0).then(|| {
        let lowered_na = if position == 0 { n_cart(la - 1) } else { na };
        let lowered_nb = if position == 1 { n_cart(lb - 1) } else { nb };
        let mut lowered_density = vec![0.0; lowered_na * lowered_nb * 3];
        for (ia, &component_a) in components_a.iter().enumerate() {
            for (ib, &component_b) in components_b.iter().enumerate() {
                let value = density[ia * nb + ib];
                for axis in 0..3 {
                    let component = if position == 0 {
                        component_a
                    } else {
                        component_b
                    };
                    let power = component[axis];
                    if power == 0 {
                        continue;
                    }
                    let (shifted_a, shifted_b) = if position == 0 {
                        let mut shifted = component_a;
                        shifted[axis] -= 1;
                        (cart_index(shifted), ib)
                    } else {
                        let mut shifted = component_b;
                        shifted[axis] -= 1;
                        (ia, cart_index(shifted))
                    };
                    lowered_density[(shifted_a * lowered_nb + shifted_b) * 3 + axis] -=
                        power as f64 * value;
                }
            }
        }
        let lowered_a = ShellRef {
            center: sa.center(),
            l: la - usize::from(position == 0),
            exps: sa.exponents(),
            coeffs: effective_a,
        };
        let lowered_b = ShellRef {
            center: sb.center(),
            l: lb - usize::from(position == 1),
            exps: sb.exponents(),
            coeffs: effective_b,
        };
        let mut weights = Vec::new();
        let transformed = os_eri::int3c2e_bra_hrr_density_weights(
            scratch,
            lowered_a,
            lowered_b,
            &lowered_density,
            3,
            &mut weights,
        );
        debug_assert!(transformed);
        if !transformed {
            unreachable!("grouped direct Coulomb lowered transpose-HRR lacks a validated class");
        }
        weights
    });

    DirectJDerivativeHrrWeights { raised, lowered }
}

fn contract_ip_energy_cart(
    derivative: &[f64],
    bra_density: &[f64],
    ket_density: &[f64],
    dims: [usize; 4],
) -> [f64; 3] {
    let [na, nb, nc, nd] = dims;
    let nbra = na * nb;
    let nket = nc * nd;
    let block_len = nbra * nket;
    debug_assert_eq!(derivative.len(), 3 * block_len);
    debug_assert_eq!(bra_density.len(), nbra);
    debug_assert_eq!(ket_density.len(), nket);
    std::array::from_fn(|axis| {
        let block = &derivative[axis * block_len..(axis + 1) * block_len];
        let mut value = 0.0;
        for ab in 0..nbra {
            let bra = bra_density[ab];
            for cd in 0..nket {
                value += bra * ket_density[cd] * block[ab * nket + cd];
            }
        }
        value
    })
}

fn direct_j_ip1_cart_into(plan: &DirectJGrad<'_>, indices: [usize; 4], work: &mut DirectJGradWork) {
    let shells = plan.basis.shells();
    let [si, sj, sk, sl] = indices;
    let quartet = [&shells[si], &shells[sj], &shells[sk], &shells[sl]];
    let l = quartet[0].l();
    let dims = [
        quartet[0].n_cart(),
        quartet[1].n_cart(),
        quartet[2].n_cart(),
        quartet[3].n_cart(),
    ];
    let block_len: usize = dims.iter().product();
    let shifted_len = |angular: usize| n_cart(angular) * dims[1] * dims[2] * dims[3];
    work.raised.resize(shifted_len(l + 1), 0.0);
    work.raised.fill(0.0);
    if l > 0 {
        work.lowered.resize(shifted_len(l - 1), 0.0);
        work.lowered.fill(0.0);
    }

    let resolved = crate::integrals::select_engine(
        quartet[0].l() + quartet[1].l(),
        quartet[2].l() + quartet[3].l(),
        quartet.iter().map(|shell| shell.n_prim()).product(),
    );
    match resolved {
        Engine::OsHgp => {
            let nsh = shells.len();
            let bra_index = si * nsh + sj;
            let ket_index = sk * nsh + sl;
            os_eri::coulomb_shell_pairs_into_scratch(
                &mut work.eri,
                ShellRef {
                    center: quartet[0].center(),
                    l: l + 1,
                    exps: quartet[0].exponents(),
                    coeffs: &plan.raised_effective[si],
                },
                shell_ref(quartet[1], &plan.effective[sj]),
                shell_ref(quartet[2], &plan.effective[sk]),
                shell_ref(quartet[3], &plan.effective[sl]),
                &plan.raised_pair_data[bra_index],
                &plan.plain_pair_data[ket_index],
                &mut work.raised,
            );
            if l > 0 {
                os_eri::coulomb_shell_pairs_into_scratch(
                    &mut work.eri,
                    ShellRef {
                        center: quartet[0].center(),
                        l: l - 1,
                        exps: quartet[0].exponents(),
                        coeffs: &plan.effective[si],
                    },
                    shell_ref(quartet[1], &plan.effective[sj]),
                    shell_ref(quartet[2], &plan.effective[sk]),
                    shell_ref(quartet[3], &plan.effective[sl]),
                    &plan.plain_pair_data[bra_index],
                    &plan.plain_pair_data[ket_index],
                    &mut work.lowered,
                );
            }
        }
        _ => {
            rys_shifted(quartet, 0, l + 1, true, None, &mut work.raised);
            if l > 0 {
                rys_shifted(quartet, 0, l - 1, false, None, &mut work.lowered);
            }
        }
    }

    work.derivative.resize(3 * block_len, 0.0);
    work.derivative.fill(0.0);
    for axis in 0..3 {
        accumulate_center_derivative(
            AxisDeriv {
                l,
                cart_axis: axis,
                outer: 1,
                inner: dims[1] * dims[2] * dims[3],
            },
            1.0,
            &work.raised,
            (l > 0).then_some(work.lowered.as_slice()),
            &mut work.derivative[axis * block_len..(axis + 1) * block_len],
        );
    }
}

fn contract_ip1_ket_cart(
    derivative: &[f64],
    ket_density: &[f64],
    dims: [usize; 4],
    bra: &mut [f64],
) {
    let [na, nb, nk, nl] = dims;
    let block_len = na * nb * nk * nl;
    debug_assert_eq!(derivative.len(), 3 * block_len);
    debug_assert_eq!(ket_density.len(), nk * nl);
    debug_assert_eq!(bra.len(), 3 * na * nb);
    for axis in 0..3 {
        let derivative = &derivative[axis * block_len..(axis + 1) * block_len];
        let bra = &mut bra[axis * na * nb..(axis + 1) * na * nb];
        for a in 0..na {
            for b in 0..nb {
                let mut value = 0.0;
                let start = (a * nb + b) * nk * nl;
                for k in 0..nk {
                    for l in 0..nl {
                        value += derivative[start + k * nl + l] * ket_density[k * nl + l];
                    }
                }
                bra[a * nb + b] += value;
            }
        }
    }
}

impl Basis {
    fn check_grad_l(&self) -> Result<(), IntegralError> {
        for s in self.shells() {
            if s.l() > MAX_GRAD_L {
                return Err(IntegralError::AngularMomentumTooHighForGradient {
                    l: s.l(),
                    max: MAX_GRAD_L,
                });
            }
        }
        Ok(())
    }

    /// Per-atom gradient of the overlap matrix, `∂S/∂R_c`.
    ///
    /// # Errors
    /// [`IntegralError::AngularMomentumTooHighForGradient`] if any shell has
    /// `l > MAX_GRAD_L`.
    pub fn overlap_grad(&self) -> Result<Gradient1e, IntegralError> {
        self.grad_1e(os::overlap_into)
    }

    /// Contract `dS/dR` with a symmetric AO matrix without materializing the
    /// `[atom, axis, AO, AO]` derivative tensor.
    ///
    /// Source pair: `pyscf/grad/rhf.py::{get_ovlp,grad_elec}`. Canonical shell
    /// pairs carry the off-diagonal factor of two, and each Cartesian block is
    /// contracted immediately into its two shell centers.
    pub fn overlap_grad_contract(&self, density: &[f64]) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.check_grad_l()?;
        let nao = self.nao();
        if density.len() != nao * nao {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao * nao,
                got: density.len(),
            });
        }

        let atoms = self.atoms();
        let shells = self.shells();
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        let mut gradient = vec![[0.0; 3]; atoms.len()];
        let mut density_cart = Vec::new();
        let mut derivative = Vec::new();
        let mut scratch = os::Grad1eScratch::default();
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().take(si + 1).enumerate() {
                cart_density_into(
                    &mut density_cart,
                    density,
                    nao,
                    [offsets[si], offsets[sj]],
                    sa,
                    sb,
                );
                let len = pair_grad_overlap_bra_into(sa, sb, &mut scratch, &mut derivative);
                let block_len = len / 3;
                let pair_scale = if si == sj { 1.0 } else { 2.0 };
                for axis in 0..3 {
                    let block = &derivative[axis * block_len..(axis + 1) * block_len];
                    let value = pair_scale * dot(&density_cart, block);
                    gradient[shell_atom[si]][axis] += value;
                    gradient[shell_atom[sj]][axis] -= value;
                }
            }
        }
        Ok(gradient)
    }

    /// Per-atom gradient of the kinetic-energy matrix, `∂T/∂R_c`.
    ///
    /// # Errors
    /// As [`Basis::overlap_grad`].
    pub fn kinetic_grad(&self) -> Result<Gradient1e, IntegralError> {
        self.grad_1e(os::kinetic_into)
    }

    /// Per-atom gradient of the nuclear-attraction matrix, `∂V/∂R_c`, for the
    /// point charges `charges = [(center, Z)]`.
    ///
    /// Includes both the basis-function derivatives and the operator
    /// (Hellmann–Feynman) term: the `1/|r−C|` operator depends on the charge
    /// position `C`, so moving the atom carrying charge `C` contributes
    /// `∂_C ⟨a|V_C|b⟩`. By the exact single-charge translational identity
    /// `∂_C = −(∂_A + ∂_B)`, this term is assembled from the same basis-center
    /// derivatives, placed on the charge's atom.
    ///
    /// # Errors
    /// [`IntegralError::AngularMomentumTooHighForGradient`] as above, or
    /// [`IntegralError::ChargeNotOnAtom`] if a charge center is not a basis atom.
    pub fn nuclear_grad(&self, charges: &[(Vec3, f64)]) -> Result<Gradient1e, IntegralError> {
        self.check_grad_l()?;
        let nao = self.nao();
        let atoms = self.atoms();
        let satom = self.shell_atom();
        let offs = self.offsets();
        let shells = self.shells();

        // Each charge must sit on a basis atom so its HF term has a home.
        let mut charge_atom = Vec::with_capacity(charges.len());
        for (c, _) in charges {
            match self.atom_at(*c) {
                Some(idx) => charge_atom.push(idx),
                None => return Err(IntegralError::ChargeNotOnAtom { center: *c }),
            }
        }

        let mut g = Gradient1e::zeros(atoms.len(), nao);
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate() {
                // Sum the per-charge single-charge derivatives. The full basis
                // derivative is Σ_charge of the single-charge one; the HF term
                // for the charge on atom cX is −(∂_A+∂_B) of that single-charge
                // integral, placed on cX.
                for (ci, &(cc, cz)) in charges.iter().enumerate() {
                    let one = [(cc, cz)];
                    let (da, db) = pair_grad_1e(sa, sb, |a, b, scale, out| {
                        os::nuclear_into(a, b, &one, scale, out);
                    });
                    let cx = charge_atom[ci];
                    let nbf = sb.n_func();
                    let (ri, ci_) = (offs[si], offs[sj]);
                    for axis in 0..3 {
                        let fa = to_func_1e(da[axis].clone(), sa, sb);
                        let fb = to_func_1e(db[axis].clone(), sa, sb);
                        let pa = |atom| Place1e {
                            atom,
                            axis,
                            row_off: ri,
                            col_off: ci_,
                        };
                        // Basis-function derivatives on the shells' own atoms.
                        add_block_1e(&mut g, pa(satom[si]), nbf, &fa, 1.0);
                        add_block_1e(&mut g, pa(satom[sj]), nbf, &fb, 1.0);
                        // Hellmann–Feynman term −(∂_A+∂_B) on the charge's atom.
                        add_block_1e(&mut g, pa(cx), nbf, &fa, -1.0);
                        add_block_1e(&mut g, pa(cx), nbf, &fb, -1.0);
                    }
                }
            }
        }
        Ok(g)
    }

    /// Contract the finite-Gaussian nuclear-attraction derivative with a
    /// symmetric AO density without materializing derivative matrices.
    ///
    /// Each entry in `charges` is `(center, Z, omega)` and represents
    /// `-Z erf(omega |r-center|)/|r-center|`. AO-center derivatives are
    /// evaluated with angular shifts. The derivative of each charge center is
    /// the negative sum of the two AO-center derivatives for that charge, by
    /// translational invariance.
    ///
    /// # Errors
    /// [`IntegralError::AngularMomentumTooHighForGradient`] if a differentiated
    /// shell would exceed the engine limit,
    /// [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`, or
    /// [`IntegralError::ChargeNotOnAtom`] if a charge center is not a basis
    /// atom.
    ///
    /// # Panics
    /// Panics if a charge center or charge is non-finite, or if `omega` is not
    /// finite and positive.
    pub fn nuclear_erf_grad_contract(
        &self,
        charges: &[(Vec3, f64, f64)],
        density: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        for &(center, charge, omega) in charges {
            assert!(
                center.iter().all(|value| value.is_finite()) && charge.is_finite(),
                "finite nuclear charges require finite centers and charges"
            );
            check_erf_omega(omega);
        }

        let mut gradient = vec![[0.0; 3]; self.atoms().len()];
        for &(center, charge, omega) in charges {
            let one = [(center, charge, omega)];
            let contribution =
                self.centered_1e_grad_contract(center, density, |a, b, scale, out| {
                    os::nuclear_erf_into(a, b, &one, scale, out);
                })?;
            add_gradient_rows(&mut gradient, &contribution);
        }
        Ok(gradient)
    }

    /// Full AO matrix derivative of finite-Gaussian attraction operators.
    ///
    /// This is the matrix-valued counterpart of
    /// [`Basis::nuclear_erf_grad_contract`] used by coupled-perturbed
    /// molecular Hessians.
    pub fn nuclear_erf_grad(
        &self,
        charges: &[(Vec3, f64, f64)],
    ) -> Result<Gradient1e, IntegralError> {
        self.check_grad_l()?;
        for &(center, charge, omega) in charges {
            assert!(
                center.iter().all(|value| value.is_finite()) && charge.is_finite(),
                "finite nuclear charges require finite centers and charges"
            );
            check_erf_omega(omega);
        }
        let mut charge_atom = Vec::with_capacity(charges.len());
        for &(center, _, _) in charges {
            charge_atom.push(
                self.atom_at(center)
                    .ok_or(IntegralError::ChargeNotOnAtom { center })?,
            );
        }

        let nao = self.nao();
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        let mut gradient = Gradient1e::zeros(self.atoms().len(), nao);
        for (si, sa) in self.shells().iter().enumerate() {
            for (sj, sb) in self.shells().iter().enumerate() {
                for (charge_index, &(center, charge, omega)) in charges.iter().enumerate() {
                    let one = [(center, charge, omega)];
                    let (derivative_a, derivative_b) =
                        pair_grad_1e(sa, sb, |a, b, scale, target| {
                            os::nuclear_erf_into(a, b, &one, scale, target);
                        });
                    for axis in 0..3 {
                        let function_a = to_func_1e(derivative_a[axis].clone(), sa, sb);
                        let function_b = to_func_1e(derivative_b[axis].clone(), sa, sb);
                        let placement = |atom| Place1e {
                            atom,
                            axis,
                            row_off: offsets[si],
                            col_off: offsets[sj],
                        };
                        add_block_1e(
                            &mut gradient,
                            placement(shell_atom[si]),
                            sb.n_func(),
                            &function_a,
                            1.0,
                        );
                        add_block_1e(
                            &mut gradient,
                            placement(shell_atom[sj]),
                            sb.n_func(),
                            &function_b,
                            1.0,
                        );
                        add_block_1e(
                            &mut gradient,
                            placement(charge_atom[charge_index]),
                            sb.n_func(),
                            &function_a,
                            -1.0,
                        );
                        add_block_1e(
                            &mut gradient,
                            placement(charge_atom[charge_index]),
                            sb.n_func(),
                            &function_b,
                            -1.0,
                        );
                    }
                }
            }
        }
        Ok(gradient)
    }

    /// Contract the derivative of
    /// `exp(-gamma |r-center|²) |r-center|^(2 radial_order)` with a symmetric
    /// AO density.
    ///
    /// AO-center derivatives are evaluated through angular shifts and the
    /// moving operator-center derivative is their exact negative sum.
    ///
    /// # Errors
    /// As [`Basis::nuclear_erf_grad_contract`].
    ///
    /// # Panics
    /// Panics if `center` is non-finite or if `gamma` is non-finite or
    /// negative.
    pub fn gaussian_radial_moment_grad_contract(
        &self,
        center: Vec3,
        gamma: f64,
        radial_order: usize,
        density: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite()) && gamma.is_finite() && gamma >= 0.0,
            "Gaussian radial moments require a finite center and gamma >= 0"
        );
        self.centered_1e_grad_contract(center, density, |a, b, scale, out| {
            os::gaussian_radial_moment_into(a, b, center, gamma, radial_order, scale, out);
        })
    }

    /// Contract the derivative of a linear combination of the four published
    /// GTH/HGH local Gaussian radial-polynomial terms with a symmetric AO
    /// density.
    pub fn gaussian_radial_polynomial_grad_contract(
        &self,
        center: Vec3,
        gamma: f64,
        coefficients: &[f64],
        density: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite())
                && gamma.is_finite()
                && gamma >= 0.0
                && coefficients.len() <= 4
                && coefficients.iter().all(|value| value.is_finite()),
            "Gaussian radial polynomials require a finite center, gamma >= 0, and at most four finite coefficients"
        );
        self.centered_1e_grad_contract(center, density, |a, b, scale, out| {
            os::gaussian_radial_polynomial_into(a, b, center, gamma, coefficients, scale, out);
        })
    }

    /// Contract the derivative of one finite-Gaussian attraction plus its
    /// centered GTH/HGH Gaussian radial polynomial in one shell-pair traversal.
    pub fn gaussian_local_potential_grad_contract(
        &self,
        center: Vec3,
        charge: f64,
        omega: f64,
        gamma: f64,
        coefficients: &[f64],
        density: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite())
                && charge.is_finite()
                && omega.is_finite()
                && omega > 0.0
                && gamma.is_finite()
                && gamma >= 0.0
                && coefficients.len() <= 4
                && coefficients.iter().all(|value| value.is_finite()),
            "Gaussian local potentials require finite parameters, omega > 0, gamma >= 0, and at most four finite polynomial coefficients"
        );
        let one = [(center, charge, omega)];
        self.centered_1e_grad_contract(center, density, |a, b, scale, out| {
            os::nuclear_erf_into(a, b, &one, scale, out);
            os::gaussian_radial_polynomial_into(a, b, center, gamma, coefficients, scale, out);
        })
    }

    /// Contract the derivative of the short-range GTH local correction that
    /// accompanies ordinary point-charge nuclear attraction.
    pub fn gaussian_local_correction_grad_contract(
        &self,
        center: Vec3,
        charge: f64,
        omega: f64,
        gamma: f64,
        coefficients: &[f64],
        density: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite())
                && charge.is_finite()
                && omega.is_finite()
                && omega > 0.0
                && gamma.is_finite()
                && gamma >= 0.0
                && coefficients.len() <= 4
                && coefficients.iter().all(|value| value.is_finite()),
            "Gaussian local corrections require finite parameters, omega > 0, gamma >= 0, and at most four finite polynomial coefficients"
        );
        let one = [(center, charge, omega)];
        self.centered_1e_grad_contract(center, density, |a, b, scale, out| {
            os::nuclear_erfc_correction_into(a, b, &one, scale, out);
            os::gaussian_radial_polynomial_into(a, b, center, gamma, coefficients, scale, out);
        })
    }

    /// Full AO matrix derivative of a centered Gaussian radial moment.
    pub fn gaussian_radial_moment_grad(
        &self,
        center: Vec3,
        gamma: f64,
        radial_order: usize,
    ) -> Result<Gradient1e, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite()) && gamma.is_finite() && gamma >= 0.0,
            "Gaussian radial moments require a finite center and gamma >= 0"
        );
        self.centered_1e_grad(center, |a, b, scale, target| {
            os::gaussian_radial_moment_into(a, b, center, gamma, radial_order, scale, target);
        })
    }

    /// Full AO derivative of one finite-Gaussian attraction plus the complete
    /// GTH/HGH local Gaussian polynomial.
    ///
    /// Both operator pieces share the same differentiated shell-pair
    /// traversal. This is the matrix-valued counterpart of
    /// [`Basis::gaussian_local_potential_grad_contract`].
    pub fn gaussian_local_potential_grad(
        &self,
        center: Vec3,
        charge: f64,
        omega: f64,
        gamma: f64,
        coefficients: &[f64],
    ) -> Result<Gradient1e, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite())
                && charge.is_finite()
                && omega.is_finite()
                && omega > 0.0
                && gamma.is_finite()
                && gamma >= 0.0
                && coefficients.len() <= 4
                && coefficients.iter().all(|value| value.is_finite()),
            "Gaussian local potentials require finite parameters, omega > 0, gamma >= 0, and at most four finite polynomial coefficients"
        );
        let one = [(center, charge, omega)];
        self.centered_1e_grad(center, |a, b, scale, target| {
            os::nuclear_erf_into(a, b, &one, scale, target);
            os::gaussian_radial_polynomial_into(a, b, center, gamma, coefficients, scale, target);
        })
    }

    /// Full AO derivative of the short-range GTH local correction that
    /// accompanies ordinary point-charge nuclear attraction.
    pub fn gaussian_local_correction_grad(
        &self,
        center: Vec3,
        charge: f64,
        omega: f64,
        gamma: f64,
        coefficients: &[f64],
    ) -> Result<Gradient1e, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite())
                && charge.is_finite()
                && omega.is_finite()
                && omega > 0.0
                && gamma.is_finite()
                && gamma >= 0.0
                && coefficients.len() <= 4
                && coefficients.iter().all(|value| value.is_finite()),
            "Gaussian local corrections require finite parameters, omega > 0, gamma >= 0, and at most four finite polynomial coefficients"
        );
        let one = [(center, charge, omega)];
        self.centered_1e_grad(center, |a, b, scale, target| {
            os::nuclear_erfc_correction_into(a, b, &one, scale, target);
            os::gaussian_radial_polynomial_into(a, b, center, gamma, coefficients, scale, target);
        })
    }

    /// Full first derivative of the rectangular projector-AO radial-moment
    /// matrix.
    ///
    /// The projector Gaussian and its radial operator move together on
    /// `center`; the explicit AO derivative is placed with opposite sign on
    /// that projector center.
    pub fn cross_radial_moment_grad_other(
        &self,
        other: &Basis,
        center: Vec3,
        radial_order: usize,
    ) -> Result<GradientRect, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite()),
            "cross radial moments require a finite center"
        );
        self.check_grad_l()?;
        other.check_grad_l()?;
        if let Some(shell) = self.shells().iter().find(|shell| shell.center() != center) {
            return Err(IntegralError::ChargeNotOnAtom {
                center: shell.center(),
            });
        }
        let center_atom = other
            .atom_at(center)
            .ok_or(IntegralError::ChargeNotOnAtom { center })?;

        let nrow = self.nao();
        let ncol = other.nao();
        let row_offsets = self.offsets();
        let column_offsets = other.offsets();
        let other_shell_atom = other.shell_atom();
        let mut gradient = GradientRect::zeros(other.atoms().len(), nrow, ncol);
        for (si, projector_shell) in self.shells().iter().enumerate() {
            for (sj, ao_shell) in other.shells().iter().enumerate() {
                let (_, derivative_other) =
                    pair_grad_1e(projector_shell, ao_shell, |a, b, scale, target| {
                        os::gaussian_radial_moment_into(
                            a,
                            b,
                            center,
                            0.0,
                            radial_order,
                            scale,
                            target,
                        );
                    });
                for axis in 0..3 {
                    let function =
                        to_func_1e(derivative_other[axis].clone(), projector_shell, ao_shell);
                    add_block_rect(
                        &mut gradient,
                        other_shell_atom[sj],
                        axis,
                        [row_offsets[si], column_offsets[sj]],
                        [projector_shell.n_func(), ao_shell.n_func()],
                        &function,
                        1.0,
                    );
                    add_block_rect(
                        &mut gradient,
                        center_atom,
                        axis,
                        [row_offsets[si], column_offsets[sj]],
                        [projector_shell.n_func(), ao_shell.n_func()],
                        &function,
                        -1.0,
                    );
                }
            }
        }
        Ok(gradient)
    }

    /// Contract the moving-center derivative of a rectangular radial-moment
    /// matrix with arbitrary row-major weights.
    ///
    /// The matrix is
    /// `M[p,mu] = <self p | |r-center|^(2 radial_order) | other mu>`.
    /// Every shell in `self` must be centered on `center`; `other` supplies the
    /// molecular atom ordering. Only the `other` AO-center derivative is
    /// evaluated explicitly. The negative contribution is placed on `center`,
    /// moving the `self` Gaussian and radial operator together. This is the
    /// derivative needed for a normalized GTH projector overlap.
    ///
    /// # Errors
    /// [`IntegralError::AngularMomentumTooHighForGradient`] if either basis
    /// contains a shell that cannot be raised by the shared derivative kernel,
    /// [`IntegralError::GammaLengthMismatch`] if
    /// `weights.len() != self.nao() * other.nao()`, or
    /// [`IntegralError::ChargeNotOnAtom`] if `center` is not an `other` atom
    /// or a `self` shell is not centered on `center`.
    pub fn cross_radial_moment_grad_other_contract(
        &self,
        other: &Basis,
        center: Vec3,
        radial_order: usize,
        weights: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite()),
            "cross radial moments require a finite center"
        );
        self.check_grad_l()?;
        other.check_grad_l()?;
        let nrow = self.nao();
        let ncol = other.nao();
        if weights.len() != nrow * ncol {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nrow * ncol,
                got: weights.len(),
            });
        }
        if let Some(shell) = self.shells().iter().find(|shell| shell.center() != center) {
            return Err(IntegralError::ChargeNotOnAtom {
                center: shell.center(),
            });
        }
        let center_atom = other
            .atom_at(center)
            .ok_or(IntegralError::ChargeNotOnAtom { center })?;

        let row_offsets = self.offsets();
        let column_offsets = other.offsets();
        let other_shell_atom = other.shell_atom();
        let mut gradient = vec![[0.0; 3]; other.atoms().len()];
        for (si, projector_shell) in self.shells().iter().enumerate() {
            for (sj, ao_shell) in other.shells().iter().enumerate() {
                let (_, derivative_other) =
                    pair_grad_1e(projector_shell, ao_shell, |a, b, scale, out| {
                        os::gaussian_radial_moment_into(
                            a,
                            b,
                            center,
                            0.0,
                            radial_order,
                            scale,
                            out,
                        );
                    });
                let rows = projector_shell.n_func();
                let columns = ao_shell.n_func();
                for axis in 0..3 {
                    let derivative =
                        to_func_1e(derivative_other[axis].clone(), projector_shell, ao_shell);
                    let mut value = 0.0;
                    for row in 0..rows {
                        let weight_offset = (row_offsets[si] + row) * ncol + column_offsets[sj];
                        let derivative_offset = row * columns;
                        value += dot(
                            &weights[weight_offset..weight_offset + columns],
                            &derivative[derivative_offset..derivative_offset + columns],
                        );
                    }
                    gradient[other_shell_atom[sj]][axis] += value;
                    gradient[center_atom][axis] -= value;
                }
            }
        }
        Ok(gradient)
    }

    fn centered_1e_grad_contract<F>(
        &self,
        center: Vec3,
        density: &[f64],
        eval: F,
    ) -> Result<Vec<[f64; 3]>, IntegralError>
    where
        F: Fn(Prim, Prim, f64, &mut [f64]),
    {
        self.check_grad_l()?;
        let nao = self.nao();
        if density.len() != nao * nao {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao * nao,
                got: density.len(),
            });
        }
        let center_atom = self
            .atom_at(center)
            .ok_or(IntegralError::ChargeNotOnAtom { center })?;
        let shells = self.shells();
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        let mut gradient = vec![[0.0; 3]; self.atoms().len()];
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().take(si + 1).enumerate() {
                let pair_scale = if si == sj { 1.0 } else { 2.0 };
                let density_cart = cart_density(density, nao, [offsets[si], offsets[sj]], sa, sb);
                let a_on_center = shell_atom[si] == center_atom;
                let b_on_center = shell_atom[sj] == center_atom;
                match (a_on_center, b_on_center) {
                    (true, true) => {
                        // Moving both AO centers together with their local
                        // operator leaves this shell-pair contribution fixed.
                    }
                    (true, false) => {
                        let derivative_b = pair_grad_1e_side(sa, sb, 1, &eval);
                        for axis in 0..3 {
                            let b = pair_scale * dot(&density_cart, &derivative_b[axis]);
                            gradient[shell_atom[sj]][axis] += b;
                            gradient[center_atom][axis] -= b;
                        }
                    }
                    (false, true) => {
                        let derivative_a = pair_grad_1e_side(sa, sb, 0, &eval);
                        for axis in 0..3 {
                            let a = pair_scale * dot(&density_cart, &derivative_a[axis]);
                            gradient[shell_atom[si]][axis] += a;
                            gradient[center_atom][axis] -= a;
                        }
                    }
                    (false, false) => {
                        let (derivative_a, derivative_b) = pair_grad_1e(sa, sb, &eval);
                        for axis in 0..3 {
                            let a = pair_scale * dot(&density_cart, &derivative_a[axis]);
                            let b = pair_scale * dot(&density_cart, &derivative_b[axis]);
                            gradient[shell_atom[si]][axis] += a;
                            gradient[shell_atom[sj]][axis] += b;
                            gradient[center_atom][axis] -= a + b;
                        }
                    }
                }
            }
        }
        Ok(gradient)
    }

    fn centered_1e_grad<F>(&self, center: Vec3, eval: F) -> Result<Gradient1e, IntegralError>
    where
        F: Fn(Prim, Prim, f64, &mut [f64]),
    {
        self.check_grad_l()?;
        let center_atom = self
            .atom_at(center)
            .ok_or(IntegralError::ChargeNotOnAtom { center })?;
        let nao = self.nao();
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        let mut gradient = Gradient1e::zeros(self.atoms().len(), nao);
        for (si, sa) in self.shells().iter().enumerate() {
            for (sj, sb) in self.shells().iter().enumerate() {
                let (derivative_a, derivative_b) = pair_grad_1e(sa, sb, &eval);
                for axis in 0..3 {
                    let function_a = to_func_1e(derivative_a[axis].clone(), sa, sb);
                    let function_b = to_func_1e(derivative_b[axis].clone(), sa, sb);
                    let placement = |atom| Place1e {
                        atom,
                        axis,
                        row_off: offsets[si],
                        col_off: offsets[sj],
                    };
                    add_block_1e(
                        &mut gradient,
                        placement(shell_atom[si]),
                        sb.n_func(),
                        &function_a,
                        1.0,
                    );
                    add_block_1e(
                        &mut gradient,
                        placement(shell_atom[sj]),
                        sb.n_func(),
                        &function_b,
                        1.0,
                    );
                    add_block_1e(
                        &mut gradient,
                        placement(center_atom),
                        sb.n_func(),
                        &function_a,
                        -1.0,
                    );
                    add_block_1e(
                        &mut gradient,
                        placement(center_atom),
                        sb.n_func(),
                        &function_b,
                        -1.0,
                    );
                }
            }
        }
        Ok(gradient)
    }

    /// Contract the molecular core-Hamiltonian derivative with a symmetric AO
    /// density without materializing full derivative matrices.
    ///
    /// This follows `pyscf/grad/rhf.py::{get_hcore,hcore_generator}`: kinetic
    /// derivatives use one derivative-specific bra recurrence, nuclear
    /// attraction uses canonical shell pairs, and every block is contracted as
    /// soon as it is produced. The nuclear operator response is placed on the
    /// charge center through translational invariance.
    pub fn hcore_grad_contract(
        &self,
        charges: &[(Vec3, f64)],
        density: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.hcore_gradient_batch(charges, &[density])
            .map(|mut gradients| gradients.remove(0))
    }

    /// Share the nuclear-attraction recurrences across a batch of symmetric densities.
    pub fn hcore_gradient_batch(
        &self,
        charges: &[(Vec3, f64)],
        densities: &[&[f64]],
    ) -> Result<Vec<Vec<[f64; 3]>>, IntegralError> {
        self.hcore_grad_contract_impl(charges, densities, None)
            .map(|(g, _)| g)
    }

    /// Contract the core-Hamiltonian derivative after tight density screening.
    ///
    /// This optional reduction reuses the SCF value-screen predicate. PySCF
    /// does not apply this predicate to core-Hamiltonian derivatives.
    pub fn hcore_grad_contract_screened(
        &self,
        charges: &[(Vec3, f64)],
        density: &[f64],
        schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(Vec<[f64; 3]>, HcoreGradientScreeningStats), IntegralError> {
        assert!(tau.is_finite() && tau >= 0.0);
        self.hcore_grad_contract_impl(charges, &[density], Some((schwarz_bounds, tau, density)))
            .map(|(mut g, stats)| (g.remove(0), stats))
    }

    fn hcore_grad_contract_impl(
        &self,
        charges: &[(Vec3, f64)],
        densities: &[&[f64]],
        screening: Option<(&[f64], f64, &[f64])>,
    ) -> Result<(Vec<Vec<[f64; 3]>>, HcoreGradientScreeningStats), IntegralError> {
        self.check_grad_l()?;
        let nao = self.nao();
        if let Some(density) = densities.iter().find(|d| d.len() != nao * nao) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao * nao,
                got: density.len(),
            });
        }

        let atoms = self.atoms();
        let mut charge_atom = Vec::with_capacity(charges.len());
        for (center, _) in charges {
            match self.atom_at(*center) {
                Some(atom) => charge_atom.push(atom),
                None => return Err(IntegralError::ChargeNotOnAtom { center: *center }),
            }
        }

        let shells = self.shells();
        let nsh = shells.len();
        if let Some((schwarz_bounds, _, _)) = screening {
            if schwarz_bounds.len() != nsh * nsh {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: nsh * nsh,
                    got: schwarz_bounds.len(),
                });
            }
        }
        let satom = self.shell_atom();
        let offsets = self.offsets();
        let mut gradients = vec![vec![[0.0; 3]; atoms.len()]; densities.len()];
        let mut cart = vec![Vec::new(); densities.len()];
        let mut stats = HcoreGradientScreeningStats {
            shell_pairs_total: nsh * (nsh + 1) / 2,
            shell_pairs_evaluated: 0,
        };
        let mut one_e_scratch = os::Grad1eScratch::default();
        let mut nuc_scratch = os::GridCoulombScratch::default();
        let mut nuc_work = NucGradWork::default();

        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().take(si + 1).enumerate() {
                let active = screening.is_none_or(|(schwarz_bounds, tau, density)| {
                    let qij = schwarz_bounds[si * nsh + sj].max(schwarz_bounds[sj * nsh + si]);
                    let density_max =
                        shell_packed_density_maximum(density, nao, &offsets, shells, si, sj);
                    pyscf_gradient_vj_prescreen(qij, density_max, tau)
                });
                if !active {
                    continue;
                }
                stats.shell_pairs_evaluated += 1;
                let pair_scale = if si == sj { 1.0 } else { 2.0 };
                for ((density_cart, density), gradient) in
                    cart.iter_mut().zip(densities).zip(&mut gradients)
                {
                    cart_density_into(
                        density_cart,
                        density,
                        nao,
                        [offsets[si], offsets[sj]],
                        sa,
                        sb,
                    );

                    // T depends only on B-A, so its ket derivative is the negative
                    // bra derivative. One specialized recurrence therefore supplies
                    // both atomic rows, matching PySCF `int1e_ipkin`.
                    let kinetic =
                        pair_grad_kinetic_bra_contract(sa, sb, density_cart, &mut one_e_scratch);
                    for axis in 0..3 {
                        let value = pair_scale * kinetic[axis];
                        gradient[satom[si]][axis] += value;
                        gradient[satom[sj]][axis] -= value;
                    }
                }
                let pair = NucGradPair::new(sa, sb);
                for (charge, &(center, z)) in charges.iter().enumerate() {
                    pair.evaluate(center, &mut nuc_scratch, &mut nuc_work);
                    for (density, gradient) in cart.iter().zip(&mut gradients) {
                        let (da, db) = pair.contract(density, &nuc_work);
                        let atom_a = satom[si];
                        let atom_b = satom[sj];
                        let atom_c = charge_atom[charge];
                        for axis in 0..3 {
                            let scale = -z * pair_scale;
                            let a = scale * da[axis];
                            let b = scale * db[axis];
                            gradient[atom_a][axis] += a;
                            gradient[atom_b][axis] += b;
                            gradient[atom_c][axis] -= a + b;
                        }
                    }
                }
            }
        }
        Ok((gradients, stats))
    }

    /// Shared 1e gradient driver for operators that do not depend on nuclear
    /// position (overlap, kinetic): only the basis-function derivatives appear.
    fn grad_1e<F>(&self, eval: F) -> Result<Gradient1e, IntegralError>
    where
        F: Fn(Prim, Prim, f64, &mut [f64]),
    {
        self.check_grad_l()?;
        let nao = self.nao();
        let atoms = self.atoms();
        let satom = self.shell_atom();
        let offs = self.offsets();
        let shells = self.shells();

        let mut g = Gradient1e::zeros(atoms.len(), nao);
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate() {
                let (da, db) = pair_grad_1e(sa, sb, &eval);
                let nbf = sb.n_func();
                let (ri, ci) = (offs[si], offs[sj]);
                for axis in 0..3 {
                    let fa = to_func_1e(da[axis].clone(), sa, sb);
                    let fb = to_func_1e(db[axis].clone(), sa, sb);
                    let pa = |atom| Place1e {
                        atom,
                        axis,
                        row_off: ri,
                        col_off: ci,
                    };
                    add_block_1e(&mut g, pa(satom[si]), nbf, &fa, 1.0);
                    add_block_1e(&mut g, pa(satom[sj]), nbf, &fb, 1.0);
                }
            }
        }
        Ok(g)
    }

    /// Per-atom gradient of the electron-repulsion tensor, `∂(ij|kl)/∂R_c`.
    ///
    /// Uses the dispatch policy ([`Engine::Auto`]); see [`Basis::eri_grad_with`]
    /// to force an engine.
    ///
    /// # Errors
    /// [`IntegralError::AngularMomentumTooHighForGradient`] if any shell has
    /// `l > MAX_GRAD_L`.
    pub fn eri_grad(&self) -> Result<GradientEri, IntegralError> {
        self.eri_grad_with(Engine::Auto)
    }

    /// Like [`Basis::eri_grad`] but forces a specific [`Engine`]. Both engines
    /// produce the same gradient to tolerance; forcing exists so tests exercise
    /// each derivative path on the same quartets.
    ///
    /// # Errors
    /// As [`Basis::eri_grad`].
    pub fn eri_grad_with(&self, engine: Engine) -> Result<GradientEri, IntegralError> {
        self.check_grad_l()?;
        let nao = self.nao();
        let atoms = self.atoms();
        let satom = self.shell_atom();
        let offs = self.offsets();
        let shells = self.shells();

        let mut g = GradientEri::zeros(atoms.len(), nao);
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate() {
                for (sk, sc) in shells.iter().enumerate() {
                    for (sl, sd) in shells.iter().enumerate() {
                        let grads = quartet_grad_eri(engine, sa, sb, sc, sd);
                        let shells4 = [sa, sb, sc, sd];
                        let atoms4 = [satom[si], satom[sj], satom[sk], satom[sl]];
                        let offs4 = [offs[si], offs[sj], offs[sk], offs[sl]];
                        for (pos, axes) in grads.iter().enumerate() {
                            for (axis, blk) in axes.iter().enumerate() {
                                let f = to_func_eri(blk.clone(), sa, sb, sc, sd);
                                add_block_eri(
                                    &mut g,
                                    atoms4[pos],
                                    axis,
                                    offs4,
                                    [
                                        shells4[0].n_func(),
                                        shells4[1].n_func(),
                                        shells4[2].n_func(),
                                        shells4[3].n_func(),
                                    ],
                                    &f,
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(g)
    }

    /// Contraction of the ERI geometric derivative with a two-particle density
    /// `gamma`, never materializing the `nao⁴` derivative tensor:
    ///
    /// ```text
    ///   F_c = Σ_{μνλσ} Γ_{μνλσ} · ∂(μν|λσ)/∂R_c        (one [x, y, z] per atom)
    /// ```
    ///
    /// `gamma` uses the same row-major `nao⁴` layout (and hence the same 8-fold
    /// symmetry convention) as [`Basis::eri`]. The result equals contracting
    /// `gamma` against each [`GradientEri::block`] of [`Basis::eri_grad`], but
    /// peak memory is one shell-quartet block instead of `natom·3·nao⁴`. Atom
    /// order is [`Basis::atoms`].
    ///
    /// Uses the dispatch policy ([`Engine::Auto`]); see
    /// [`Basis::eri_grad_contract_with`] to force an engine.
    ///
    /// # Errors
    /// [`IntegralError::AngularMomentumTooHighForGradient`] if any shell has
    /// `l > MAX_GRAD_L`, or [`IntegralError::GammaLengthMismatch`] if
    /// `gamma.len() != nao⁴`.
    pub fn eri_grad_contract(&self, gamma: &[f64]) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.eri_grad_contract_with(Engine::Auto, gamma)
    }

    /// Factorized Coulomb-energy derivative for
    /// `gamma[μ,ν,κ,λ] = 0.5 * density[μ,ν] * density[κ,λ]`.
    ///
    /// This is algebraically identical to [`Basis::eri_grad_contract`] with
    /// the stated two-particle density, but it never materializes an
    /// `nao^4` coefficient tensor. The shell-quartet traversal and atom order
    /// remain the same as the general contraction.
    pub fn eri_grad_contract_coulomb_density(
        &self,
        density: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.check_grad_l()?;
        let nao = self.nao();
        if density.len() != nao * nao {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao * nao,
                got: density.len(),
            });
        }
        let atoms = self.atoms();
        let satom = self.shell_atom();
        let offs = self.offsets();
        let shells = self.shells();
        let mut forces = vec![[0.0_f64; 3]; atoms.len()];
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate() {
                for (sk, sc) in shells.iter().enumerate() {
                    for (sl, sd) in shells.iter().enumerate() {
                        let grads = quartet_grad_eri(Engine::Auto, sa, sb, sc, sd);
                        let atoms4 = [satom[si], satom[sj], satom[sk], satom[sl]];
                        let offs4 = [offs[si], offs[sj], offs[sk], offs[sl]];
                        let n4 = [sa.n_func(), sb.n_func(), sc.n_func(), sd.n_func()];
                        for (pos, axes) in grads.iter().enumerate() {
                            for (axis, block) in axes.iter().enumerate() {
                                let functions = to_func_eri(block.clone(), sa, sb, sc, sd);
                                forces[atoms4[pos]][axis] += dot_block_eri_coulomb_density(
                                    density, nao, offs4, n4, &functions,
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(forces)
    }

    /// Nuclear derivative of the Coulomb matrix `J[D]` at fixed AO density.
    ///
    /// The returned block is `d J[D] / dR_(atom,axis)`.  It contracts each
    /// differentiated shell quartet with `D_kl` in place, avoiding the
    /// `natom * 3 * nao^4` tensor produced by [`Basis::eri_grad`].
    pub fn coulomb_matrix_grad(&self, density: &[f64]) -> Result<Gradient1e, IntegralError> {
        self.check_grad_l()?;
        let nao = self.nao();
        if density.len() != nao * nao {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao * nao,
                got: density.len(),
            });
        }
        let atoms = self.atoms();
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        let shells = self.shells();
        let mut out = Gradient1e::zeros(atoms.len(), nao);
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate() {
                for (sk, sc) in shells.iter().enumerate() {
                    for (sl, sd) in shells.iter().enumerate() {
                        let derivatives = quartet_grad_eri(Engine::Auto, sa, sb, sc, sd);
                        let quartet = [sa, sb, sc, sd];
                        let off = [offsets[si], offsets[sj], offsets[sk], offsets[sl]];
                        let dims = [sa.n_func(), sb.n_func(), sc.n_func(), sd.n_func()];
                        for position in 0..4 {
                            for axis in 0..3 {
                                let block = to_func_eri(
                                    derivatives[position][axis].clone(),
                                    quartet[0],
                                    quartet[1],
                                    quartet[2],
                                    quartet[3],
                                );
                                let target = out.block_mut(
                                    [
                                        shell_atom[si],
                                        shell_atom[sj],
                                        shell_atom[sk],
                                        shell_atom[sl],
                                    ][position],
                                    axis,
                                );
                                add_coulomb_matrix_block(target, density, nao, off, dims, &block);
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Fused first derivatives for the RI-J Coulomb Hessian and H1 build.
    ///
    /// This is the analytical counterpart of
    /// `df.hessian.rhf._int3c_wrapper`/`_int2c_wrapper`: shell derivatives are
    /// contracted immediately with the AO density and auxiliary coefficients,
    /// avoiding dense derivative 3-center and metric tensors.
    pub fn rij_first_derivative(
        &self,
        aux: &Basis,
        density: &[f64],
        coefficients: &[f64],
    ) -> Result<RijFirstDerivative, IntegralError> {
        self.check_grad_l()?;
        aux.check_grad_l()?;
        let nao = self.nao();
        let naux = aux.nao();
        if density.len() != nao * nao {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao * nao,
                got: density.len(),
            });
        }
        if coefficients.len() != naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: naux,
                got: coefficients.len(),
            });
        }

        let atoms = self.atoms();
        let shell_atom = self.shell_atom();
        let aux_atom = aux
            .shells()
            .iter()
            .map(|shell| {
                atoms
                    .iter()
                    .position(|center| *center == shell.center())
                    .ok_or(IntegralError::ChargeNotOnAtom {
                        center: shell.center(),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let offsets = self.offsets();
        let aux_offsets = aux.offsets();
        let shells = self.shells();
        let aux_shells = aux.shells();
        let natom = atoms.len();
        let nc = natom * 3;
        use rayon::prelude::*;
        let projection_locks: Vec<std::sync::Mutex<Vec<f64>>> = (0..nc)
            .map(|_| std::sync::Mutex::new(vec![0.0; nao * nao]))
            .collect();
        let pairs_3c: Vec<(usize, usize)> = (0..shells.len())
            .flat_map(|si| (0..=si).map(move |sj| (si, sj)))
            .collect();
        let rhs = pairs_3c
            .into_par_iter()
            .fold(
                || vec![0.0; nc * naux],
                |mut local_rhs, (si, sj)| {
                    let (sa, sb) = (&shells[si], &shells[sj]);
                    let pair_scale = if si == sj { 1.0 } else { 2.0 };
                    let (off_i, off_j) = (offsets[si], offsets[sj]);
                    let (ni, nj) = (sa.n_func(), sb.n_func());
                    let (at_i, at_j) = (shell_atom[si], shell_atom[sj]);
                    let mut local_proj = vec![0.0; nc * ni * nj];
                    let mut touched = vec![false; nc];
                    for (sp, sc) in aux_shells.iter().enumerate() {
                        let at_p = aux_atom[sp];
                        if at_i == at_j && at_j == at_p {
                            continue;
                        }
                        let dummy = unit_s(sc.center());
                        let quartet = [sa, sb, sc, &dummy];
                        let off_p = aux_offsets[sp];
                        let np = sc.n_func();
                        let d0 = quartet_grad_eri_pos(Engine::Auto, quartet, 0);
                        let d1 = quartet_grad_eri_pos(Engine::Auto, quartet, 1);
                        for axis in 0..3 {
                            let b0 = to_func_eri(d0[axis].clone(), sa, sb, sc, &dummy);
                            let b1 = to_func_eri(d1[axis].clone(), sa, sb, sc, &dummy);
                            let c0 = at_i * 3 + axis;
                            let c1 = at_j * 3 + axis;
                            let c2 = at_p * 3 + axis;
                            touched[c0] = true;
                            touched[c1] = true;
                            touched[c2] = true;
                            let (v0, v1, v2) = (c0 * naux, c1 * naux, c2 * naux);
                            let (p0, p1, p2) = (c0 * ni * nj, c1 * ni * nj, c2 * ni * nj);
                            for i in 0..ni {
                                let gi = off_i + i;
                                for j in 0..nj {
                                    let gj = off_j + j;
                                    let d = density[gi * nao + gj];
                                    let mut proj0 = 0.0;
                                    let mut proj1 = 0.0;
                                    let base = (i * nj + j) * np;
                                    for p in 0..np {
                                        let gp = off_p + p;
                                        let x0 = b0[base + p];
                                        let x1 = b1[base + p];
                                        let x2 = -(x0 + x1);
                                        let pd = pair_scale * d;
                                        local_rhs[v0 + gp] += pd * x0;
                                        local_rhs[v1 + gp] += pd * x1;
                                        local_rhs[v2 + gp] += pd * x2;
                                        let c_gp = coefficients[gp];
                                        proj0 += c_gp * x0;
                                        proj1 += c_gp * x1;
                                    }
                                    let ij = i * nj + j;
                                    local_proj[p0 + ij] += proj0;
                                    local_proj[p1 + ij] += proj1;
                                    local_proj[p2 + ij] -= proj0 + proj1;
                                }
                            }
                        }
                    }
                    for coord in 0..nc {
                        if !touched[coord] {
                            continue;
                        }
                        let mut target = projection_locks[coord].lock().unwrap();
                        let src = &local_proj[coord * ni * nj..(coord + 1) * ni * nj];
                        for i in 0..ni {
                            let gi = off_i + i;
                            for j in 0..nj {
                                let gj = off_j + j;
                                let val = src[i * nj + j];
                                target[gi * nao + gj] += val;
                                if si != sj {
                                    target[gj * nao + gi] += val;
                                }
                            }
                        }
                    }
                    local_rhs
                },
            )
            .reduce(
                || vec![0.0; nc * naux],
                |mut a, b| {
                    for (dst, src) in a.iter_mut().zip(b) {
                        *dst += src;
                    }
                    a
                },
            );
        let mut projection = Gradient1e::zeros(natom, nao);
        for (coord, lock) in projection_locks.into_iter().enumerate() {
            let block = lock.into_inner().unwrap();
            projection
                .block_mut(coord / 3, coord % 3)
                .copy_from_slice(&block);
        }

        let pairs_2c: Vec<(usize, usize)> = (0..aux_shells.len())
            .flat_map(|sp| (0..sp).map(move |sq| (sp, sq)))
            .filter(|&(sp, sq)| aux_atom[sp] != aux_atom[sq])
            .collect();
        let metric_action = pairs_2c
            .into_par_iter()
            .fold(
                || vec![0.0; nc * naux],
                |mut local_metric, (sp, sq)| {
                    let (sa, sb) = (&aux_shells[sp], &aux_shells[sq]);
                    let dummy_a = unit_s(sa.center());
                    let dummy_b = unit_s(sb.center());
                    let quartet = [sa, &dummy_a, sb, &dummy_b];
                    let (at_p, at_q) = (aux_atom[sp], aux_atom[sq]);
                    let (off_p, off_q) = (aux_offsets[sp], aux_offsets[sq]);
                    let (np, nq) = (sa.n_func(), sb.n_func());
                    let d0 = quartet_grad_eri_pos(Engine::Auto, quartet, 0);
                    for axis in 0..3 {
                        let block = to_func_eri(d0[axis].clone(), sa, &dummy_a, sb, &dummy_b);
                        let v0 = (at_p * 3 + axis) * naux;
                        let v1 = (at_q * 3 + axis) * naux;
                        for p in 0..np {
                            let gp = off_p + p;
                            for q in 0..nq {
                                let gq = off_q + q;
                                let value = block[p * nq + q];
                                let a = value * coefficients[gq];
                                let b = value * coefficients[gp];
                                local_metric[v0 + gp] += a;
                                local_metric[v0 + gq] += b;
                                local_metric[v1 + gp] -= a;
                                local_metric[v1 + gq] -= b;
                            }
                        }
                    }
                    local_metric
                },
            )
            .reduce(
                || vec![0.0; nc * naux],
                |mut a, b| {
                    for (dst, src) in a.iter_mut().zip(b) {
                        *dst += src;
                    }
                    a
                },
            );

        Ok(RijFirstDerivative {
            natom,
            naux,
            rhs,
            metric_action,
            projection,
        })
    }

    /// Contract ordered RI-J derivatives with packed symmetric densities and distinct metric fits.
    /// Density rows use packed AO pairs. Coefficient rows use auxiliary functions.
    pub fn rij_pair_gradients(
        &self,
        aux: &Basis,
        nset: usize,
        density: &[f64],
        left: &[f64],
        right: &[f64],
        pairs: &[(usize, usize)],
    ) -> Result<Vec<Vec<f64>>, IntegralError> {
        use rayon::prelude::*;
        self.check_grad_l()?;
        aux.check_grad_l()?;
        let nao = self.nao();
        for (actual, expected) in [
            (density.len(), nao * (nao + 1) / 2 * nset),
            (left.len(), aux.nao() * nset),
            (right.len(), aux.nao() * nset),
        ] {
            if actual != expected {
                return Err(IntegralError::GammaLengthMismatch {
                    expected,
                    got: actual,
                });
            }
        }
        if let Some(i) = pairs.iter().flat_map(|&(a, b)| [a, b]).find(|&i| i >= nset) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nset,
                got: i + 1,
            });
        }
        let atoms = self.atoms();
        let nc = atoms.len() * 3;
        let aux_atom = aux
            .shells()
            .iter()
            .map(|s| {
                atoms
                    .iter()
                    .position(|r| *r == s.center())
                    .ok_or(IntegralError::ChargeNotOnAtom { center: s.center() })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let zero = || vec![0.; nc * pairs.len()];
        let sum = |mut a: Vec<f64>, b: Vec<f64>| {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
            a
        };
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        let aux_offsets = aux.offsets();
        let shell_pairs = (0..self.shells().len())
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .collect::<Vec<_>>();
        let mut force = shell_pairs
            .into_par_iter()
            .fold(zero, |mut force, (si, sj)| {
                let (a, b) = (&self.shells()[si], &self.shells()[sj]);
                let (ai, aj) = (shell_atom[si], shell_atom[sj]);
                for (sp, p) in aux.shells().iter().enumerate() {
                    let ap = aux_atom[sp];
                    if ai == aj && aj == ap {
                        continue;
                    }
                    let dummy = unit_s(p.center());
                    let quartet = [a, b, p, &dummy];
                    let da = quartet_grad_eri_pos(Engine::Auto, quartet, 0);
                    let db = quartet_grad_eri_pos(Engine::Auto, quartet, 1);
                    for (axis, (ca, cb)) in da.into_iter().zip(db).enumerate() {
                        let xa = to_func_eri(ca, a, b, p, &dummy);
                        let xb = to_func_eri(cb, a, b, p, &dummy);
                        for i in 0..a.n_func() {
                            let gi = offsets[si] + i;
                            for j in 0..b.n_func() {
                                let gj = offsets[sj] + j;
                                if gj > gi {
                                    continue;
                                }
                                let d = &density[(gi * (gi + 1) / 2 + gj) * nset..];
                                for k in 0..p.n_func() {
                                    let idx = (i * b.n_func() + j) * p.n_func() + k;
                                    let off = (aux_offsets[sp] + k) * nset;
                                    for (slot, &(l, r)) in pairs.iter().enumerate() {
                                        let w = d[r] * left[off + l] + d[l] * right[off + r];
                                        let (u, v) = (w * xa[idx], w * xb[idx]);
                                        let f = &mut force[slot * nc..];
                                        f[3 * ai + axis] += u;
                                        f[3 * aj + axis] += v;
                                        f[3 * ap + axis] -= u + v;
                                    }
                                }
                            }
                        }
                    }
                }
                force
            })
            .reduce(zero, sum);
        let metric = (0..aux.shells().len())
            .into_par_iter()
            .fold(zero, |mut force, sp| {
                let a = &aux.shells()[sp];
                let da = unit_s(a.center());
                for (sq, b) in aux.shells()[..sp].iter().enumerate() {
                    if aux_atom[sp] == aux_atom[sq] {
                        continue;
                    }
                    let db = unit_s(b.center());
                    let grad = quartet_grad_eri_pos(Engine::Auto, [a, &da, b, &db], 0);
                    for (axis, cart) in grad.into_iter().enumerate() {
                        let block = to_func_eri(cart, a, &da, b, &db);
                        for i in 0..a.n_func() {
                            let u = (aux_offsets[sp] + i) * nset;
                            for j in 0..b.n_func() {
                                let v = (aux_offsets[sq] + j) * nset;
                                for (slot, &(l, r)) in pairs.iter().enumerate() {
                                    let value = block[i * b.n_func() + j]
                                        * (left[u + l] * right[v + r] + left[v + l] * right[u + r]);
                                    force[slot * nc + 3 * aux_atom[sp] + axis] -= value;
                                    force[slot * nc + 3 * aux_atom[sq] + axis] += value;
                                }
                            }
                        }
                    }
                }
                force
            })
            .reduce(zero, sum);
        for (dst, v) in force.iter_mut().zip(metric) {
            *dst += v;
        }
        Ok((0..pairs.len())
            .map(|i| force[i * nc..(i + 1) * nc].to_vec())
            .collect())
    }

    /// Like [`Basis::eri_grad_contract`] but forces a specific [`Engine`].
    /// Both engines produce the same contraction to tolerance.
    ///
    /// # Errors
    /// As [`Basis::eri_grad_contract`].
    pub fn eri_grad_contract_with(
        &self,
        engine: Engine,
        gamma: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.check_grad_l()?;
        let nao = self.nao();
        let nao4 = nao.pow(4);
        if gamma.len() != nao4 {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao4,
                got: gamma.len(),
            });
        }
        if matches!(engine, Engine::Auto | Engine::OsHgp) {
            let nao_pair = nao * (nao + 1) / 2;
            let mut gamma_tril = vec![0.0_f64; nao_pair * nao_pair];
            for i in 0..nao {
                let i_tril = i * (i + 1) / 2;
                for j in 0..=i {
                    let ij = i_tril + j;
                    for k in 0..nao {
                        let k_tril = k * (k + 1) / 2;
                        for l in 0..=k {
                            let kl = k_tril + l;
                            if kl > ij {
                                continue;
                            }
                            let val = 0.125
                                * (gamma[((i * nao + j) * nao + k) * nao + l]
                                    + gamma[((j * nao + i) * nao + k) * nao + l]
                                    + gamma[((i * nao + j) * nao + l) * nao + k]
                                    + gamma[((j * nao + i) * nao + l) * nao + k]
                                    + gamma[((k * nao + l) * nao + i) * nao + j]
                                    + gamma[((l * nao + k) * nao + i) * nao + j]
                                    + gamma[((k * nao + l) * nao + j) * nao + i]
                                    + gamma[((l * nao + k) * nao + j) * nao + i]);
                            gamma_tril[ij * nao_pair + kl] = val;
                            gamma_tril[kl * nao_pair + ij] = val;
                        }
                    }
                }
            }
            return self.eri_grad_contract_tril(&gamma_tril);
        }
        let atoms = self.atoms();
        let satom = self.shell_atom();
        let offs = self.offsets();
        let shells = self.shells();

        let mut forces = vec![[0.0_f64; 3]; atoms.len()];
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate() {
                for (sk, sc) in shells.iter().enumerate() {
                    for (sl, sd) in shells.iter().enumerate() {
                        let grads = quartet_grad_eri(engine, sa, sb, sc, sd);
                        let atoms4 = [satom[si], satom[sj], satom[sk], satom[sl]];
                        let offs4 = [offs[si], offs[sj], offs[sk], offs[sl]];
                        let n4 = [sa.n_func(), sb.n_func(), sc.n_func(), sd.n_func()];
                        for (pos, axes) in grads.iter().enumerate() {
                            for (axis, blk) in axes.iter().enumerate() {
                                let f = to_func_eri(blk.clone(), sa, sb, sc, sd);
                                forces[atoms4[pos]][axis] +=
                                    dot_block_eri(gamma, nao, offs4, n4, &f);
                            }
                        }
                    }
                }
            }
        }
        Ok(forces)
    }

    /// Fast parallel two-electron derivative contraction with an 8-fold symmetric
    /// lower-triangular packed 2-RDM `gamma_tril` of shape `(nao_pair, nao_pair)`
    /// where `nao_pair = nao * (nao + 1) / 2`.
    ///
    /// For any AO quadruple `(i, j, k, l)`, `gamma_tril[tril(i,j) * nao_pair + tril(k,l)]`
    /// equals the 8-fold symmetrized 2-RDM element `Γ̃_{ijkl}` (with no extra
    /// off-diagonal factor of 2 pre-baked into `gamma_tril`).
    pub fn eri_grad_contract_tril(
        &self,
        gamma_tril: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        use rayon::prelude::*;

        self.check_grad_l()?;
        let nao = self.nao();
        let nao_pair = nao * (nao + 1) / 2;
        if gamma_tril.len() != nao_pair * nao_pair {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao_pair * nao_pair,
                got: gamma_tril.len(),
            });
        }
        let natom = self.atoms().len();
        let shells = self.shells();
        let nsh = shells.len();
        if nsh == 0 || natom == 0 {
            return Ok(vec![[0.0; 3]; natom]);
        }
        let satom = self.shell_atom();
        let offs = self.offsets();
        let pairs = canonical_shell_pairs(nsh);
        let n_pairs = pairs.len();
        let effective = shells.iter().map(effective_coeffs).collect::<Vec<_>>();
        let pair_data = pairs
            .iter()
            .map(|&(si, sj)| {
                os_eri::shell_pair_data(
                    shell_ref(&shells[si], &effective[si]),
                    shell_ref(&shells[sj], &effective[sj]),
                )
            })
            .collect::<Vec<_>>();

        // Precompute per-shell-pair function->Cartesian transform matrices
        // and Cartesian pair offsets.
        let mut cart_pair_offs = Vec::with_capacity(n_pairs + 1);
        let mut pair_transforms = Vec::with_capacity(n_pairs);
        let mut total_cart_pairs = 0_usize;
        for &(si, sj) in &pairs {
            cart_pair_offs.push(total_cart_pairs);
            let sa = &shells[si];
            let sb = &shells[sj];
            let na_f = sa.n_func();
            let nb_f = sb.n_func();
            let na_c = sa.n_cart();
            let nb_c = sb.n_cart();
            let n_f = na_f * nb_f;
            let n_c = na_c * nb_c;
            total_cart_pairs += n_c;
            let ma = shell_transform_ref(sa);
            let mb = shell_transform_ref(sb);
            if ma.is_none() && mb.is_none() {
                pair_transforms.push(None);
            } else {
                let mut mat = vec![0.0_f64; n_f * n_c];
                for a in 0..na_f {
                    for ac in 0..na_c {
                        let ca = ma.map_or(if a == ac { 1.0 } else { 0.0 }, |m| m[a * na_c + ac]);
                        if ca == 0.0 {
                            continue;
                        }
                        for b in 0..nb_f {
                            for bc in 0..nb_c {
                                let cb = mb
                                    .map_or(if b == bc { 1.0 } else { 0.0 }, |m| m[b * nb_c + bc]);
                                mat[(a * nb_f + b) * n_c + (ac * nb_c + bc)] = ca * cb;
                            }
                        }
                    }
                }
                pair_transforms.push(Some(mat));
            }
        }
        cart_pair_offs.push(total_cart_pairs);

        let tril_idx = |i: usize, j: usize| -> usize {
            if i >= j {
                i * (i + 1) / 2 + j
            } else {
                j * (j + 1) / 2 + i
            }
        };

        // Pass 1: Transform ket pairs from function space to Cartesian space
        // across all `nao_pair` bra rows, baking in the weight `4.0 * w_ket`.
        let mut half_cart = vec![0.0_f64; nao_pair * total_cart_pairs];
        half_cart
            .par_chunks_mut(total_cart_pairs)
            .enumerate()
            .for_each(|(ij, dst_row)| {
                let src_row = &gamma_tril[ij * nao_pair..(ij + 1) * nao_pair];
                for (ket_idx, &(sk, sl)) in pairs.iter().enumerate() {
                    let sc = &shells[sk];
                    let sd = &shells[sl];
                    let nc_f = sc.n_func();
                    let nd_f = sd.n_func();
                    let n_c = sc.n_cart() * sd.n_cart();
                    let weight = if sk == sl { 4.0 } else { 8.0 };
                    let dst = &mut dst_row[cart_pair_offs[ket_idx]..cart_pair_offs[ket_idx + 1]];
                    if let Some(mat) = pair_transforms[ket_idx].as_deref() {
                        for c in 0..nc_f {
                            let k = offs[sk] + c;
                            for d in 0..nd_f {
                                let l = offs[sl] + d;
                                let val = weight * src_row[tril_idx(k, l)];
                                if val == 0.0 {
                                    continue;
                                }
                                let m_row = &mat[(c * nd_f + d) * n_c..(c * nd_f + d + 1) * n_c];
                                for (out, &m) in dst.iter_mut().zip(m_row) {
                                    *out += val * m;
                                }
                            }
                        }
                    } else {
                        for c in 0..nc_f {
                            let k = offs[sk] + c;
                            for d in 0..nd_f {
                                let l = offs[sl] + d;
                                dst[c * nd_f + d] = weight * src_row[tril_idx(k, l)];
                            }
                        }
                    }
                }
            });

        // Pass 2 & 3: Parallel loop over canonical bra shell pairs `si >= sj`.
        let forces = (0..n_pairs)
            .into_par_iter()
            .fold(
                || {
                    (
                        vec![[0.0_f64; 3]; natom],
                        os_eri::EriScratch::default(),
                        Vec::<f64>::new(),
                        Vec::<f64>::new(),
                        Vec::<f64>::new(),
                    )
                },
                |(mut local_forces, mut scratch, mut bra_cart, mut deriv_a, mut deriv_b),
                 bra_idx| {
                    let (si, sj) = pairs[bra_idx];
                    if pair_data[bra_idx].is_empty() {
                        return (local_forces, scratch, bra_cart, deriv_a, deriv_b);
                    }
                    let sa = &shells[si];
                    let sb = &shells[sj];
                    let na_f = sa.n_func();
                    let nb_f = sb.n_func();
                    let nbra_c = sa.n_cart() * sb.n_cart();

                    bra_cart.resize(nbra_c * total_cart_pairs, 0.0);
                    bra_cart.fill(0.0);
                    if let Some(mat) = pair_transforms[bra_idx].as_deref() {
                        for a in 0..na_f {
                            let i = offs[si] + a;
                            for b in 0..nb_f {
                                let j = offs[sj] + b;
                                let ij = tril_idx(i, j);
                                let src_row =
                                    &half_cart[ij * total_cart_pairs..(ij + 1) * total_cart_pairs];
                                let m_row =
                                    &mat[(a * nb_f + b) * nbra_c..(a * nb_f + b + 1) * nbra_c];
                                for (ab_c, &m) in m_row.iter().enumerate() {
                                    if m == 0.0 {
                                        continue;
                                    }
                                    let dst_row = &mut bra_cart
                                        [ab_c * total_cart_pairs..(ab_c + 1) * total_cart_pairs];
                                    for (out, &val) in dst_row.iter_mut().zip(src_row) {
                                        *out += m * val;
                                    }
                                }
                            }
                        }
                    } else {
                        for a in 0..na_f {
                            let i = offs[si] + a;
                            for b in 0..nb_f {
                                let j = offs[sj] + b;
                                let ij = tril_idx(i, j);
                                let src_row =
                                    &half_cart[ij * total_cart_pairs..(ij + 1) * total_cart_pairs];
                                let ab_c = a * nb_f + b;
                                bra_cart[ab_c * total_cart_pairs..(ab_c + 1) * total_cart_pairs]
                                    .copy_from_slice(src_row);
                            }
                        }
                    }

                    let atom_i = satom[si];
                    let atom_j = satom[sj];
                    for (ket_idx, &(sk, sl)) in pairs.iter().enumerate() {
                        if pair_data[ket_idx].is_empty() {
                            continue;
                        }
                        if atom_i == atom_j && atom_i == satom[sk] && atom_i == satom[sl] {
                            continue;
                        }
                        let ket_c0 = cart_pair_offs[ket_idx];
                        let ket_c1 = cart_pair_offs[ket_idx + 1];
                        let nket_c = ket_c1 - ket_c0;

                        let mut max_g = 0.0_f64;
                        for ab_c in 0..nbra_c {
                            let slice = &bra_cart[ab_c * total_cart_pairs + ket_c0
                                ..ab_c * total_cart_pairs + ket_c1];
                            for &v in slice {
                                max_g = max_g.max(v.abs());
                            }
                        }
                        if max_g <= 1.0e-15 {
                            continue;
                        }

                        let sc = &shells[sk];
                        let sd = &shells[sl];
                        let nblock = nbra_c * nket_c;
                        deriv_a.resize(3 * nblock, 0.0);
                        deriv_b.resize(3 * nblock, 0.0);
                        let fused = os_eri::int2e_ip_ab_pairs_into_scratch(
                            &mut scratch,
                            shell_ref(sa, &effective[si]),
                            shell_ref(sb, &effective[sj]),
                            shell_ref(sc, &effective[sk]),
                            shell_ref(sd, &effective[sl]),
                            &pair_data[bra_idx],
                            &pair_data[ket_idx],
                            &mut deriv_a,
                            &mut deriv_b,
                        );
                        debug_assert!(fused);

                        for axis in 0..3 {
                            let da_blk = &deriv_a[axis * nblock..(axis + 1) * nblock];
                            let mut sum_a = 0.0_f64;
                            for ab_c in 0..nbra_c {
                                let g_row = &bra_cart[ab_c * total_cart_pairs + ket_c0
                                    ..ab_c * total_cart_pairs + ket_c1];
                                let d_row = &da_blk[ab_c * nket_c..(ab_c + 1) * nket_c];
                                for (&g, &d) in g_row.iter().zip(d_row) {
                                    sum_a += g * d;
                                }
                            }
                            local_forces[atom_i][axis] += sum_a;
                            if si != sj {
                                let db_blk = &deriv_b[axis * nblock..(axis + 1) * nblock];
                                let mut sum_b = 0.0_f64;
                                for ab_c in 0..nbra_c {
                                    let g_row = &bra_cart[ab_c * total_cart_pairs + ket_c0
                                        ..ab_c * total_cart_pairs + ket_c1];
                                    let d_row = &db_blk[ab_c * nket_c..(ab_c + 1) * nket_c];
                                    for (&g, &d) in g_row.iter().zip(d_row) {
                                        sum_b += g * d;
                                    }
                                }
                                local_forces[atom_j][axis] += sum_b;
                            }
                        }
                    }

                    (local_forces, scratch, bra_cart, deriv_a, deriv_b)
                },
            )
            .map(|(local_forces, _, _, _, _)| local_forces)
            .reduce(
                || vec![[0.0_f64; 3]; natom],
                |mut a, b| {
                    for (fa, fb) in a.iter_mut().zip(b) {
                        fa[0] += fb[0];
                        fa[1] += fb[1];
                        fa[2] += fb[2];
                    }
                    a
                },
            );
        Ok(forces)
    }

    /// Like [`Basis::eri_grad_contract`] but over the chosen [`EriKernel`] —
    /// the density-contracted geometric ERI derivative of the long-range
    /// (range-separated) operator, for forces of RSH SCF energies.
    ///
    /// - [`EriKernel::Coulomb`] routes to [`Basis::eri_grad_contract`] itself:
    ///   the output is **bit-identical**.
    /// - [`EriKernel::Erf`]`{ omega }` evaluates the derivative of
    ///   `erf(ω·r₁₂)/r₁₂` integrals on the Rys engine. The attenuation enters
    ///   **only** through the 0th-order kernel (`F_m → F_m^ω`, realized as the
    ///   root/weight transform `x → s·x(sT)`, `w → √s·w(sT)` with
    ///   `s = ω²/(ρ+ω²)`); the Gaussian center-derivative relation
    ///   `∂/∂A χ = 2α·χ_{l+1} − l·χ_{l−1}` acts on the basis functions, not the
    ///   two-electron operator, so the transform commutes with the gradient
    ///   structure and the Coulomb recurrences are reused unchanged
    ///   (Gill & Adamson, *Chem. Phys. Lett.* **261**, 105 (1996); Ahlrichs,
    ///   *Phys. Chem. Chem. Phys.* **8**, 3072 (2006)).
    ///
    /// Same units, layout (`Vec<[f64; 3]>` in [`Basis::atoms`] order), `gamma`
    /// convention, and `l ≤ MAX_GRAD_L` limit as [`Basis::eri_grad_contract`].
    ///
    /// # Errors
    /// As [`Basis::eri_grad_contract`].
    ///
    /// # Panics
    /// Panics if `k` is `Erf { omega }` with `ω ≤ 0`, NaN, or infinite.
    pub fn eri_grad_contract_kernel(
        &self,
        gamma: &[f64],
        k: EriKernel,
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        match k {
            EriKernel::Coulomb => return self.eri_grad_contract(gamma),
            EriKernel::Erf { omega } => check_erf_omega(omega),
            EriKernel::Erfc { omega } => crate::integrals::check_erfc_omega(omega),
        }
        self.check_grad_l()?;
        let nao = self.nao();
        let nao4 = nao.pow(4);
        if gamma.len() != nao4 {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao4,
                got: gamma.len(),
            });
        }
        let atoms = self.atoms();
        let satom = self.shell_atom();
        let offs = self.offsets();
        let shells = self.shells();

        let mut forces = vec![[0.0_f64; 3]; atoms.len()];
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate() {
                for (sk, sc) in shells.iter().enumerate() {
                    for (sl, sd) in shells.iter().enumerate() {
                        let grads = match k {
                            EriKernel::Coulomb => unreachable!(),
                            EriKernel::Erf { omega } => quartet_grad_eri_erf(omega, sa, sb, sc, sd),
                            EriKernel::Erfc { omega } => {
                                quartet_grad_eri_erfc(omega, sa, sb, sc, sd)
                            }
                        };
                        let atoms4 = [satom[si], satom[sj], satom[sk], satom[sl]];
                        let offs4 = [offs[si], offs[sj], offs[sk], offs[sl]];
                        let n4 = [sa.n_func(), sb.n_func(), sc.n_func(), sd.n_func()];
                        for (pos, axes) in grads.iter().enumerate() {
                            for (axis, blk) in axes.iter().enumerate() {
                                let f = to_func_eri(blk.clone(), sa, sb, sc, sd);
                                forces[atoms4[pos]][axis] +=
                                    dot_block_eri(gamma, nao, offs4, n4, &f);
                            }
                        }
                    }
                }
            }
        }
        Ok(forces)
    }

    /// Density-contracted geometric gradient of the **3-center** density-fitting
    /// Coulomb integrals `(μν|P)`:
    ///
    /// ```text
    ///   F_c = Σ_{μν,P} Γ_{μν,P} · ∂(μν|P)/∂R_c        (one [x, y, z] per atom)
    /// ```
    ///
    /// `μν` run over `self` (the orbital basis) and `P` over `aux`; `gamma` is
    /// row-major `[μ, ν, P]` with `P` fastest — the same layout as the dense
    /// [`Eri3cBuilder::build`](crate::Eri3cBuilder::build) tensor, length `nao²·naux`. No symmetry of
    /// `gamma` is assumed (the full `μν` sweep is contracted; a `μν`-symmetric
    /// `gamma` simply works).
    ///
    /// **Atom convention:** `aux` must sit on exactly the atoms of `self`
    /// ([`Basis::atoms`] lists bitwise equal, including order — the practical
    /// RI case where the fitting basis shares the orbital basis's centers).
    /// The result has one `[x, y, z]` per shared atom, in [`Basis::atoms`]
    /// order, and sums to zero over atoms (translational invariance).
    ///
    /// The derivative is taken via the same zero-exponent unit-`s` dummy
    /// construction as [`Basis::eri_3c_block`]; only the three **real** centers
    /// (`μ`, `ν`, `P`) are differentiated — the dummy is the constant function
    /// `1`, which does not move with any atom, so its center derivative is
    /// exactly zero by construction (it is never evaluated). Uses the
    /// [`Engine::Auto`] dispatch policy.
    ///
    /// # Errors
    /// - [`IntegralError::AngularMomentumTooHighForGradient`] if any shell of
    ///   `self` or `aux` has `l > MAX_GRAD_L`.
    /// - [`IntegralError::ChargeNotOnAtom`] if `aux.atoms() != self.atoms()`
    ///   (reused as the atom-mismatch error — the enum is exhaustive, so no new
    ///   variant is added; `center` is the first non-shared / out-of-order
    ///   atom).
    /// - [`IntegralError::GammaLengthMismatch`] if
    ///   `gamma.len() != nao²·naux`.
    pub fn eri_3c_grad_contract(
        &self,
        aux: &Basis,
        gamma: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.check_grad_l()?;
        aux.check_grad_l()?;
        let atoms = self.atoms();
        let aux_atoms = aux.atoms();
        if aux_atoms != atoms {
            return Err(IntegralError::ChargeNotOnAtom {
                center: first_mismatched_atom(&atoms, &aux_atoms),
            });
        }
        let nao = self.nao();
        let naux = aux.nao();
        let expected = nao * nao * naux;
        if gamma.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: gamma.len(),
            });
        }
        let satom = self.shell_atom();
        let aatom = aux.shell_atom();
        let offs = self.offsets();
        let aoffs = aux.offsets();
        let shells = self.shells();

        let mut forces = vec![[0.0_f64; 3]; atoms.len()];
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate() {
                for (sp, sx) in aux.shells().iter().enumerate() {
                    let dummy = unit_s(sx.center());
                    let quartet = [sa, sb, sx, &dummy];
                    let atoms3 = [satom[si], satom[sj], aatom[sp]];
                    let off3 = [offs[si], offs[sj], aoffs[sp]];
                    let n3 = [sa.n_func(), sb.n_func(), sx.n_func()];
                    // Differentiate the three real centers only; the dummy
                    // (pos 3) has exactly zero derivative and is skipped.
                    for pos in 0..3 {
                        let axes = quartet_grad_eri_pos(Engine::Auto, quartet, pos);
                        for (axis, blk) in axes.into_iter().enumerate() {
                            let f = to_func_eri(blk, sa, sb, sx, &dummy);
                            forces[atoms3[pos]][axis] +=
                                dot_block_3c(gamma, nao, naux, off3, n3, &f);
                        }
                    }
                }
            }
        }
        Ok(forces)
    }

    /// Build a reusable RI-J derivative plan for a symmetric AO density.
    pub fn rij_grad<'a>(
        &'a self,
        aux: &'a Basis,
        density: &'a [f64],
        coefficients: &[f64],
    ) -> Result<RijGrad<'a>, IntegralError> {
        self.rij_grad_impl(aux, density, coefficients, None)
    }

    /// Build an RI-J derivative plan after tight three-center screening.
    ///
    /// The plan reuses `CVHFnr3c2e_vj_pass1_prescreen` with the current AO
    /// density. PySCF does not apply this value-integral predicate to its
    /// three-center derivative loop. The plan compacts rejected shell triples
    /// before recurrence work.
    pub fn rij_grad_screened<'a>(
        &'a self,
        aux: &'a Basis,
        density: &'a [f64],
        coefficients: &[f64],
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<RijGrad<'a>, IntegralError> {
        assert!(tau.is_finite() && tau >= 0.0);
        self.rij_grad_impl(
            aux,
            density,
            coefficients,
            Some((schwarz_bounds, aux_schwarz_bounds, tau)),
        )
    }

    fn rij_grad_impl<'a>(
        &'a self,
        aux: &'a Basis,
        density: &'a [f64],
        coefficients: &[f64],
        screening: Option<(&[f64], &[f64], f64)>,
    ) -> Result<RijGrad<'a>, IntegralError> {
        self.check_grad_l()?;
        aux.check_grad_l()?;
        let atoms = self.atoms();
        let aux_atoms = aux.atoms();
        if aux_atoms != atoms {
            return Err(IntegralError::ChargeNotOnAtom {
                center: first_mismatched_atom(&atoms, &aux_atoms),
            });
        }
        let nao = self.nao();
        let naux = aux.nao();
        if density.len() != nao * nao {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nao * nao,
                got: density.len(),
            });
        }
        if coefficients.len() != naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: naux,
                got: coefficients.len(),
            });
        }
        let shell_atom = self.shell_atom();
        let aux_atom = aux.shell_atom();
        let offsets = self.offsets();
        let aoffs = aux.offsets();
        let shells = self.shells();
        let aux_shells = aux.shells();
        let nsh = shells.len();
        if let Some((schwarz_bounds, aux_schwarz_bounds, _)) = screening {
            if schwarz_bounds.len() != nsh * nsh {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: nsh * nsh,
                    got: schwarz_bounds.len(),
                });
            }
            if aux_schwarz_bounds.len() != aux_shells.len() {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: aux_shells.len(),
                    got: aux_schwarz_bounds.len(),
                });
            }
        }
        let dummies = aux_shells
            .iter()
            .map(|shell| unit_s(shell.center()))
            .collect::<Vec<_>>();
        let shell_eff = shells.iter().map(effective_coeffs).collect::<Vec<_>>();
        let aux_eff = aux_shells.iter().map(effective_coeffs).collect::<Vec<_>>();
        let dummy_eff = dummies.iter().map(effective_coeffs).collect::<Vec<_>>();
        let mut aux_cart = Vec::with_capacity(aux_shells.iter().map(Shell::n_cart).sum());
        let mut aux_cart_ranges = Vec::with_capacity(aux_shells.len());
        for (sp, sx) in aux_shells.iter().enumerate() {
            let start = aux_cart.len();
            aux_cart.extend(cart_coefficients(coefficients, aoffs[sp], sx));
            aux_cart_ranges.push((start, aux_cart.len()));
        }

        let mut aux_pairs = os_eri::PairStore::default();
        for sp in 0..aux_shells.len() {
            aux_pairs.push(
                shell_ref(&aux_shells[sp], &aux_eff[sp]),
                shell_ref(&dummies[sp], &dummy_eff[sp]),
            );
        }
        let mut aux_groups = std::collections::BTreeMap::new();
        for (sp, sx) in aux_shells.iter().enumerate() {
            aux_groups
                .entry((sx.l(), sx.n_prim()))
                .or_insert_with(Vec::new)
                .push(sp);
        }
        if let Some((_, aux_schwarz_bounds, _)) = screening {
            for group in aux_groups.values_mut() {
                group.sort_by(|&left, &right| {
                    aux_schwarz_bounds[right]
                        .total_cmp(&aux_schwarz_bounds[left])
                        .then_with(|| left.cmp(&right))
                });
            }
        }
        let aux_groups = aux_groups
            .into_values()
            .map(|shells| AuxGroup { shells })
            .collect::<Vec<_>>();
        let full_pair_count = nsh * (nsh + 1) / 2;
        let full_auxiliary_cost = aux_shells
            .iter()
            .map(|shell| shell.n_cart().saturating_mul(shell.n_prim()))
            .sum::<usize>();
        let mut active_group_counts = Vec::new();
        let mut pairs = Vec::with_capacity(full_pair_count);
        let mut active_aux_shell_triples = 0usize;
        for si in 0..nsh {
            for sj in 0..=si {
                let pair_screening = screening.map(|(schwarz_bounds, aux_bounds, tau)| {
                    let qij = schwarz_bounds[si * nsh + sj].max(schwarz_bounds[sj * nsh + si]);
                    let density_max =
                        shell_packed_density_maximum(density, nao, &offsets, shells, si, sj);
                    (qij, density_max, aux_bounds, tau)
                });
                let pair_start = active_group_counts.len();
                let mut auxiliary_cost = 0usize;
                for group in &aux_groups {
                    let active_count = pair_screening.map_or(group.shells.len(), |screening| {
                        let (qij, density_max, aux_bounds, tau) = screening;
                        group.shells.partition_point(|&sp| {
                            pyscf_gradient_vj_prescreen(qij * aux_bounds[sp], density_max, tau)
                        })
                    });
                    active_group_counts.push(
                        u32::try_from(active_count)
                            .expect("one auxiliary group must fit in a u32 shell count"),
                    );
                    active_aux_shell_triples += active_count;
                    auxiliary_cost = auxiliary_cost.saturating_add(
                        group.shells[..active_count]
                            .iter()
                            .map(|&sp| {
                                aux_shells[sp]
                                    .n_cart()
                                    .saturating_mul(aux_shells[sp].n_prim())
                            })
                            .sum::<usize>(),
                    );
                }
                if auxiliary_cost > 0 {
                    pairs.push(RijGradPair {
                        shells: [si, sj],
                        active_group_counts: pair_start..active_group_counts.len(),
                        auxiliary_cost,
                    });
                } else {
                    active_group_counts.truncate(pair_start);
                }
            }
        }

        Ok(RijGrad {
            main: self,
            aux,
            density,
            nao,
            natom: atoms.len(),
            shell_atom,
            aux_atom,
            offsets,
            shell_eff,
            aux_eff,
            dummies,
            dummy_eff,
            aux_cart,
            aux_cart_ranges,
            aux_pairs,
            aux_groups,
            active_group_counts,
            pairs,
            full_pair_count,
            active_aux_shell_triples,
            full_auxiliary_cost,
        })
    }

    /// RI-J 3-center derivative for a symmetric AO density.
    ///
    /// Off-diagonal shell blocks represent both `(i,j)` and `(j,i)` and carry
    /// a factor of two. The contraction remains factorized as
    /// `density[μ,ν] * coefficients[P]`.
    pub fn eri_3c_grad_contract_rij(
        &self,
        aux: &Basis,
        density: &[f64],
        coefficients: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        let plan = self.rij_grad(aux, density, coefficients)?;
        Ok(plan.eval(0..plan.len()))
    }

    /// Density-contracted geometric gradient of the **2-center** density-fitting
    /// Coulomb metric `(P|Q)` over `self` as the auxiliary basis:
    ///
    /// ```text
    ///   F_c = Σ_{PQ} γ_{PQ} · ∂(P|Q)/∂R_c             (one [x, y, z] per atom)
    /// ```
    ///
    /// `gamma` is row-major `[naux, naux]` (`naux = `[`Basis::nao`]), the same
    /// layout as [`Basis::eri_2c`]. The contraction is the **full** double sum
    /// `Σ_{PQ} γ_{PQ} ∂(P|Q)` with **no implicit symmetrization** — an
    /// asymmetric `gamma` is contracted as given (`(P|Q) = (Q|P)`, so a caller
    /// holding only a triangle should symmetrize first).
    ///
    /// Both centers `P` and `Q` are differentiated with the same
    /// center-derivative recurrences as [`Basis::eri_grad_contract`]; the two
    /// zero-exponent unit-`s` dummies are constant functions with exactly zero
    /// derivative and are never differentiated. Result is per atom in
    /// [`Basis::atoms`] order and sums to zero over atoms. Uses the
    /// [`Engine::Auto`] dispatch policy.
    ///
    /// # Errors
    /// [`IntegralError::AngularMomentumTooHighForGradient`] if any shell has
    /// `l > MAX_GRAD_L`, or [`IntegralError::GammaLengthMismatch`] if
    /// `gamma.len() != naux²`.
    pub fn eri_2c_grad_contract(&self, gamma: &[f64]) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.check_grad_l()?;
        let naux = self.nao();
        let expected = naux * naux;
        if gamma.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: gamma.len(),
            });
        }
        let atoms = self.atoms();
        let satom = self.shell_atom();
        let offs = self.offsets();
        let shells = self.shells();
        let dummies: Vec<Shell> = shells.iter().map(|s| unit_s(s.center())).collect();

        let mut forces = vec![[0.0_f64; 3]; atoms.len()];
        for (p, sp) in shells.iter().enumerate() {
            for (q, sq) in shells.iter().enumerate() {
                let quartet = [sp, &dummies[p], sq, &dummies[q]];
                let off2 = [offs[p], offs[q]];
                let n2 = [sp.n_func(), sq.n_func()];
                // Differentiate the two real centers (quartet positions 0 and
                // 2); the dummies (positions 1 and 3) have exactly zero
                // derivative and are skipped.
                for (pos, atom) in [(0, satom[p]), (2, satom[q])] {
                    let axes = quartet_grad_eri_pos(Engine::Auto, quartet, pos);
                    for (axis, blk) in axes.into_iter().enumerate() {
                        let f = to_func_eri(blk, sp, &dummies[p], sq, &dummies[q]);
                        forces[atom][axis] += dot_block_2c(gamma, naux, off2, n2, &f);
                    }
                }
            }
        }
        Ok(forces)
    }

    /// Factorized metric derivative `scale * c^T d(P|Q) c`.
    ///
    /// This is the RI-J metric term used by the molecular Coulomb gradient. It
    /// traverses canonical auxiliary-shell pairs and contracts Cartesian
    /// derivative blocks in place, avoiding the dense `naux * naux` outer
    /// product required by [`Self::eri_2c_grad_contract`].
    pub fn eri_2c_grad_contract_factor(
        &self,
        coefficients: &[f64],
        scale: f64,
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.eri_2c_grad_contract_factor_with_workers(coefficients, scale, 1)
    }

    /// Parallel factorized metric derivative on the current Rayon pool.
    ///
    /// Translational invariance gives `d(P|Q)/dQ = -d(P|Q)/dP`.
    /// The contraction evaluates one derivative recurrence per canonical pair.
    /// Pairs on one atom cancel without recurrence work.
    pub fn eri_2c_grad_contract_factor_with_workers(
        &self,
        coefficients: &[f64],
        scale: f64,
        workers: usize,
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.check_grad_l()?;
        let naux = self.nao();
        if coefficients.len() != naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: naux,
                got: coefficients.len(),
            });
        }
        let atoms = self.atoms();
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        let shells = self.shells();
        let dummies = shells
            .iter()
            .map(|shell| unit_s(shell.center()))
            .collect::<Vec<_>>();
        let cart = shells
            .iter()
            .enumerate()
            .map(|(shell, value)| cart_coefficients(coefficients, offsets[shell], value))
            .collect::<Vec<_>>();

        let mut pairs = Vec::new();
        for p in 0..shells.len() {
            for q in 0..=p {
                if shell_atom[p] != shell_atom[q] {
                    pairs.push((p, q));
                }
            }
        }
        if pairs.is_empty() {
            return Ok(vec![[0.0; 3]; atoms.len()]);
        }

        let worker_count = workers
            .max(1)
            .min(pairs.len())
            .min(rayon::current_num_threads());
        let ranges = fixed_pair_ranges(pairs.len());
        let evaluate = |range: std::ops::Range<usize>| {
            let mut forces = vec![[0.0; 3]; atoms.len()];
            for &(p, q) in &pairs[range] {
                accumulate_metric_factor_pair(
                    &mut forces,
                    shells,
                    &dummies,
                    &cart,
                    &shell_atom,
                    p,
                    q,
                    scale,
                );
            }
            forces
        };
        let partials = if worker_count == 1 {
            ranges.into_iter().map(evaluate).collect::<Vec<_>>()
        } else {
            use rayon::prelude::*;
            ranges.into_par_iter().map(evaluate).collect::<Vec<_>>()
        };
        let mut forces = vec![[0.0; 3]; atoms.len()];
        for partial in partials {
            for (dst, src) in forces.iter_mut().zip(partial) {
                for axis in 0..3 {
                    dst[axis] += src[axis];
                }
            }
        }
        Ok(forces)
    }

    /// Per-atom geometric gradient of the density-fitted 4-center ERI tensor
    /// `∂(μν|κλ)_DF / ∂R_c`, assembled from 3-center `∂(μν|P)/∂R_c` and
    /// 2-center `∂(P|Q)/∂R_c` derivatives and the fitted auxiliary coefficients
    /// `c_p_pair` (`C_{P, tril(μ,ν)} = Σ_Q (J^{-1})_{PQ} (Q|μν)`) of shape
    /// `[naux, nao_pair]` where `nao_pair = nao * (nao + 1) / 2`.
    pub fn df_eri_grad(&self, aux: &Basis, c_p_pair: &[f64]) -> Result<GradientEri, IntegralError> {
        self.check_grad_l()?;
        aux.check_grad_l()?;
        let atoms = self.atoms();
        let aux_atoms = aux.atoms();
        if aux_atoms != atoms {
            return Err(IntegralError::ChargeNotOnAtom {
                center: first_mismatched_atom(&atoms, &aux_atoms),
            });
        }
        let nao = self.nao();
        let nao2 = nao * nao;
        let nao_pair = nao * (nao + 1) / 2;
        let naux = aux.nao();
        let expected = naux * nao_pair;
        if c_p_pair.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: c_p_pair.len(),
            });
        }

        let natom = atoms.len();
        let ndir = natom * 3;
        let satom = self.shell_atom();
        let aatom = aux.shell_atom();
        let offs = self.offsets();
        let aoffs = aux.offsets();
        let shells = self.shells();
        let aux_shells = aux.shells();
        let dummies: Vec<Shell> = aux_shells.iter().map(|s| unit_s(s.center())).collect();

        let mut d3c = vec![0.0_f64; ndir * naux * nao2];
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate() {
                for (sp, sx) in aux_shells.iter().enumerate() {
                    let dummy = &dummies[sp];
                    let quartet = [sa, sb, sx, dummy];
                    let atoms3 = [satom[si], satom[sj], aatom[sp]];
                    let off3 = [offs[si], offs[sj], aoffs[sp]];
                    let n3 = [sa.n_func(), sb.n_func(), sx.n_func()];
                    for pos in 0..3 {
                        let axes = quartet_grad_eri_pos(Engine::Auto, quartet, pos);
                        let atom = atoms3[pos];
                        for (axis, blk) in axes.into_iter().enumerate() {
                            let f = to_func_eri(blk, sa, sb, sx, dummy);
                            let dir_base = (atom * 3 + axis) * naux * nao2;
                            for i in 0..n3[0] {
                                let gi = off3[0] + i;
                                for j in 0..n3[1] {
                                    let gj = off3[1] + j;
                                    let uv = gi * nao + gj;
                                    let f_base = (i * n3[1] + j) * n3[2];
                                    for p in 0..n3[2] {
                                        let gp = off3[2] + p;
                                        d3c[dir_base + gp * nao2 + uv] += f[f_base + p];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut d2c = vec![0.0_f64; ndir * naux * naux];
        for (p, sp) in aux_shells.iter().enumerate() {
            for (q, sq) in aux_shells.iter().enumerate() {
                let quartet = [sp, &dummies[p], sq, &dummies[q]];
                let off2 = [aoffs[p], aoffs[q]];
                let n2 = [sp.n_func(), sq.n_func()];
                for (pos, atom) in [(0, aatom[p]), (2, aatom[q])] {
                    let axes = quartet_grad_eri_pos(Engine::Auto, quartet, pos);
                    for (axis, blk) in axes.into_iter().enumerate() {
                        let f = to_func_eri(blk, sp, &dummies[p], sq, &dummies[q]);
                        let dir_base = (atom * 3 + axis) * naux * naux;
                        for ip in 0..n2[0] {
                            let gp = off2[0] + ip;
                            for iq in 0..n2[1] {
                                let gq = off2[1] + iq;
                                d2c[dir_base + gp * naux + gq] += f[ip * n2[1] + iq];
                            }
                        }
                    }
                }
            }
        }

        // Expand c_p_pair [naux, nao_pair] to c_full [naux, nao2]
        let mut c_full = vec![0.0_f64; naux * nao2];
        for p in 0..naux {
            let src = &c_p_pair[p * nao_pair..(p + 1) * nao_pair];
            let dst = &mut c_full[p * nao2..(p + 1) * nao2];
            for u in 0..nao {
                let u_tril = u * (u + 1) / 2;
                for v in 0..=u {
                    let val = src[u_tril + v];
                    dst[u * nao + v] = val;
                    dst[v * nao + u] = val;
                }
            }
        }

        let mut g = GradientEri::zeros(natom, nao);
        let nao4 = nao2 * nao2;
        for dir in 0..ndir {
            let d3c_dir = &d3c[dir * naux * nao2..(dir + 1) * naux * nao2];
            let d2c_dir = &d2c[dir * naux * naux..(dir + 1) * naux * naux];
            let mut tilde = d3c_dir.to_vec();
            for p in 0..naux {
                for q in 0..naux {
                    let w = -0.5 * d2c_dir[p * naux + q];
                    if w == 0.0 {
                        continue;
                    }
                    let c_q = &c_full[q * nao2..(q + 1) * nao2];
                    let t_p = &mut tilde[p * nao2..(p + 1) * nao2];
                    for uv in 0..nao2 {
                        t_p[uv] += w * c_q[uv];
                    }
                }
            }
            let out_dir = &mut g.data[dir * nao4..(dir + 1) * nao4];
            for p in 0..naux {
                let t_p = &tilde[p * nao2..(p + 1) * nao2];
                let c_p = &c_full[p * nao2..(p + 1) * nao2];
                for uv in 0..nao2 {
                    let t_uv = t_p[uv];
                    let c_uv = c_p[uv];
                    let row = &mut out_dir[uv * nao2..(uv + 1) * nao2];
                    for kl in 0..nao2 {
                        row[kl] += t_uv * c_p[kl] + c_uv * t_p[kl];
                    }
                }
            }
        }

        Ok(g)
    }

    /// Per-atom geometric gradients of the 3-center Coulomb integrals `∂(μν|P)/∂R_c`
    /// (packed in lower-triangular orbital pairs `μ >= ν` of shape `[natom * 3, naux, nao_pair]`)
    /// and the 2-center auxiliary metric `∂(P|Q)/∂R_c` (of shape `[natom * 3, naux, naux]`).
    pub fn df_3c_tril_2c_grad(&self, aux: &Basis) -> Result<(Vec<f64>, Vec<f64>), IntegralError> {
        self.check_grad_l()?;
        aux.check_grad_l()?;
        let atoms = self.atoms();
        let aux_atoms = aux.atoms();
        if aux_atoms != atoms {
            return Err(IntegralError::ChargeNotOnAtom {
                center: first_mismatched_atom(&atoms, &aux_atoms),
            });
        }
        let nao = self.nao();
        let nao_pair = nao * (nao + 1) / 2;
        let naux = aux.nao();
        let natom = atoms.len();
        let ndir = natom * 3;
        let satom = self.shell_atom();
        let aatom = aux.shell_atom();
        let offs = self.offsets();
        let aoffs = aux.offsets();
        let shells = self.shells();
        let aux_shells = aux.shells();
        let dummies: Vec<Shell> = aux_shells.iter().map(|s| unit_s(s.center())).collect();

        let mut d3c_tril = vec![0.0_f64; ndir * naux * nao_pair];
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells[..=si].iter().enumerate() {
                for (sp, sx) in aux_shells.iter().enumerate() {
                    let dummy = &dummies[sp];
                    let quartet = [sa, sb, sx, dummy];
                    let atoms3 = [satom[si], satom[sj], aatom[sp]];
                    let off3 = [offs[si], offs[sj], aoffs[sp]];
                    let n3 = [sa.n_func(), sb.n_func(), sx.n_func()];
                    for pos in 0..3 {
                        let axes = quartet_grad_eri_pos(Engine::Auto, quartet, pos);
                        let atom = atoms3[pos];
                        for (axis, blk) in axes.into_iter().enumerate() {
                            let f = to_func_eri(blk, sa, sb, sx, dummy);
                            let dir_base = (atom * 3 + axis) * naux * nao_pair;
                            for i in 0..n3[0] {
                                let gi = off3[0] + i;
                                for j in 0..n3[1] {
                                    let gj = off3[1] + j;
                                    if gi < gj {
                                        continue;
                                    }
                                    let pair = gi * (gi + 1) / 2 + gj;
                                    let f_base = (i * n3[1] + j) * n3[2];
                                    for p in 0..n3[2] {
                                        let gp = off3[2] + p;
                                        d3c_tril[dir_base + gp * nao_pair + pair] += f[f_base + p];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut d2c = vec![0.0_f64; ndir * naux * naux];
        for (p, sp) in aux_shells.iter().enumerate() {
            for (q, sq) in aux_shells.iter().enumerate() {
                let quartet = [sp, &dummies[p], sq, &dummies[q]];
                let off2 = [aoffs[p], aoffs[q]];
                let n2 = [sp.n_func(), sq.n_func()];
                for (pos, atom) in [(0, aatom[p]), (2, aatom[q])] {
                    let axes = quartet_grad_eri_pos(Engine::Auto, quartet, pos);
                    for (axis, blk) in axes.into_iter().enumerate() {
                        let f = to_func_eri(blk, sp, &dummies[p], sq, &dummies[q]);
                        let dir_base = (atom * 3 + axis) * naux * naux;
                        for ip in 0..n2[0] {
                            let gp = off2[0] + ip;
                            for iq in 0..n2[1] {
                                let gq = off2[1] + iq;
                                d2c[dir_base + gp * naux + gq] += f[ip * n2[1] + iq];
                            }
                        }
                    }
                }
            }
        }

        Ok((d3c_tril, d2c))
    }
}

const METRIC_REDUCTION_RANGE_COUNT: usize = 64;

fn fixed_pair_ranges(pair_count: usize) -> Vec<std::ops::Range<usize>> {
    let range_count = METRIC_REDUCTION_RANGE_COUNT.min(pair_count);
    (0..range_count)
        .map(|range| range * pair_count / range_count..(range + 1) * pair_count / range_count)
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn accumulate_metric_factor_pair(
    forces: &mut [[f64; 3]],
    shells: &[Shell],
    dummies: &[Shell],
    cart: &[Vec<f64>],
    shell_atom: &[usize],
    p: usize,
    q: usize,
    scale: f64,
) {
    let sp = &shells[p];
    let sq = &shells[q];
    let quartet = [sp, &dummies[p], sq, &dummies[q]];
    let pair_scale = if p == q { scale } else { 2.0 * scale };
    let axes = quartet_grad_eri_pos(Engine::Auto, quartet, 0);
    let atom_p = shell_atom[p];
    let atom_q = shell_atom[q];
    debug_assert_ne!(atom_p, atom_q);
    for (axis, block) in axes.into_iter().enumerate() {
        let value = pair_scale * dot_outer(&cart[p], &cart[q], &block);
        forces[atom_p][axis] += value;
        forces[atom_q][axis] -= value;
    }
}

struct NucGradPair {
    a_up: os::GridCoulombPair,
    a_dn: Option<os::GridCoulombPair>,
    b_up: os::GridCoulombPair,
    b_dn: Option<os::GridCoulombPair>,
    la: usize,
    lb: usize,
}

#[derive(Default)]
struct NucGradWork {
    a_up: Vec<f64>,
    a_dn: Vec<f64>,
    b_up: Vec<f64>,
    b_dn: Vec<f64>,
}

impl NucGradPair {
    fn new(sa: &Shell, sb: &Shell) -> Self {
        Self {
            a_up: shifted_grid_pair(sa, sb, 0, sa.l() + 1, true),
            a_dn: (sa.l() > 0).then(|| shifted_grid_pair(sa, sb, 0, sa.l() - 1, false)),
            b_up: shifted_grid_pair(sa, sb, 1, sb.l() + 1, true),
            b_dn: (sb.l() > 0).then(|| shifted_grid_pair(sa, sb, 1, sb.l() - 1, false)),
            la: sa.l(),
            lb: sb.l(),
        }
    }

    fn evaluate(&self, center: Vec3, scratch: &mut os::GridCoulombScratch, work: &mut NucGradWork) {
        for (pair, block) in [
            (Some(&self.a_up), &mut work.a_up),
            (self.a_dn.as_ref(), &mut work.a_dn),
            (Some(&self.b_up), &mut work.b_up),
            (self.b_dn.as_ref(), &mut work.b_dn),
        ] {
            if let Some(pair) = pair {
                resize_for_pair(block, pair.dims());
                pair.eval_into(center, scratch, block);
            }
        }
    }

    fn contract(&self, density: &[f64], work: &NucGradWork) -> ([f64; 3], [f64; 3]) {
        (
            contract_shifted(
                density,
                self.la,
                self.lb,
                0,
                &work.a_up,
                self.a_dn.as_ref().map(|_| work.a_dn.as_slice()),
            ),
            contract_shifted(
                density,
                self.la,
                self.lb,
                1,
                &work.b_up,
                self.b_dn.as_ref().map(|_| work.b_dn.as_slice()),
            ),
        )
    }
}

fn shifted_grid_pair(
    sa: &Shell,
    sb: &Shell,
    pos: usize,
    shifted_l: usize,
    raised: bool,
) -> os::GridCoulombPair {
    let mut prims = Vec::with_capacity(sa.n_prim() * sb.n_prim());
    for pi in 0..sa.n_prim() {
        for pj in 0..sb.n_prim() {
            let mut scale = sa.primitive_coeff(pi) * sb.primitive_coeff(pj);
            if raised {
                scale *= 2.0
                    * if pos == 0 {
                        sa.exponents()[pi]
                    } else {
                        sb.exponents()[pj]
                    };
            }
            prims.push((sa.exponents()[pi], sb.exponents()[pj], scale));
        }
    }
    os::GridCoulombPair::new(
        if pos == 0 { shifted_l } else { sa.l() },
        if pos == 1 { shifted_l } else { sb.l() },
        sa.center(),
        sb.center(),
        &prims,
    )
}

fn resize_for_pair(buffer: &mut Vec<f64>, dims: (usize, usize)) {
    buffer.resize(dims.0 * dims.1, 0.0);
}

fn contract_shifted(
    density: &[f64],
    la: usize,
    lb: usize,
    pos: usize,
    raised: &[f64],
    lowered: Option<&[f64]>,
) -> [f64; 3] {
    let comps_a = cart_components(la);
    let comps_b = cart_components(lb);
    let nb = comps_b.len();
    let raised_nb = if pos == 1 { n_cart(lb + 1) } else { nb };
    let lowered_nb = if pos == 1 && lb > 0 {
        n_cart(lb - 1)
    } else {
        nb
    };
    let mut out = [0.0; 3];
    for (ia, &ca) in comps_a.iter().enumerate() {
        for (ib, &cb) in comps_b.iter().enumerate() {
            let d = density[ia * nb + ib];
            if d == 0.0 {
                continue;
            }
            for axis in 0..3 {
                let (up, power, down) = if pos == 0 {
                    let mut shifted = ca;
                    shifted[axis] += 1;
                    let up = raised[cart_index(shifted) * nb + ib];
                    let down = lowered.filter(|_| ca[axis] > 0).map(|block| {
                        let mut shifted = ca;
                        shifted[axis] -= 1;
                        block[cart_index(shifted) * nb + ib]
                    });
                    (up, ca[axis], down)
                } else {
                    let mut shifted = cb;
                    shifted[axis] += 1;
                    let up = raised[ia * raised_nb + cart_index(shifted)];
                    let down = lowered.filter(|_| cb[axis] > 0).map(|block| {
                        let mut shifted = cb;
                        shifted[axis] -= 1;
                        block[ia * lowered_nb + cart_index(shifted)]
                    });
                    (up, cb[axis], down)
                };
                out[axis] += d * (up - power as f64 * down.unwrap_or(0.0));
            }
        }
    }
    out
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn add_gradient_rows(target: &mut [[f64; 3]], source: &[[f64; 3]]) {
    debug_assert_eq!(target.len(), source.len());
    for (target, source) in target.iter_mut().zip(source) {
        for axis in 0..3 {
            target[axis] += source[axis];
        }
    }
}

fn dot_outer(left: &[f64], right_values: &[f64], matrix: &[f64]) -> f64 {
    let mut value = 0.0;
    for (row, &left_value) in left.iter().enumerate() {
        for (col, &right_value) in right_values.iter().enumerate() {
            value =
                (left_value * right_value).mul_add(matrix[row * right_values.len() + col], value);
        }
    }
    value
}

fn pair_grad_direct_side_into(
    sa: &Shell,
    sb: &Shell,
    kernel: fn(Prim, Prim, f64, &mut [f64], &mut os::Grad1eScratch),
    scratch: &mut os::Grad1eScratch,
    out: &mut Vec<f64>,
) -> usize {
    let len = 3 * sa.n_cart() * sb.n_cart();
    if out.len() < len {
        out.resize(len, 0.0);
    }
    out[..len].fill(0.0);
    for pi in 0..sa.n_prim() {
        for pj in 0..sb.n_prim() {
            let a = Prim::new(sa.exponents()[pi], sa.center(), sa.l());
            let b = Prim::new(sb.exponents()[pj], sb.center(), sb.l());
            let scale = sa.primitive_coeff(pi) * sb.primitive_coeff(pj);
            kernel(a, b, scale, &mut out[..len], &mut *scratch);
        }
    }
    len
}

pub(crate) fn pair_grad_overlap_bra_into(
    sa: &Shell,
    sb: &Shell,
    scratch: &mut os::Grad1eScratch,
    out: &mut Vec<f64>,
) -> usize {
    pair_grad_direct_side_into(sa, sb, os::overlap_grad_bra_into, scratch, out)
}

/// Contract an overlap value and its three bra-center derivatives from one
/// primitive recurrence per shell pair. The packed output is
/// `[S, S_x, S_y, S_z, cart_a, cart_b]`.
#[cfg(test)]
pub(crate) fn pair_overlap_value_grad_bra_into(
    sa: &Shell,
    sb: &Shell,
    scratch: &mut os::Grad1eScratch,
    out: &mut Vec<f64>,
) -> usize {
    let ncart = sa.n_cart() * sb.n_cart();
    let len = 4 * ncart;
    if out.len() < len {
        out.resize(len, 0.0);
    }
    out[..len].fill(0.0);
    let (value, gradient) = out[..len].split_at_mut(ncart);
    for pi in 0..sa.n_prim() {
        for pj in 0..sb.n_prim() {
            os::overlap_value_grad_bra_into(
                Prim::new(sa.exponents()[pi], sa.center(), sa.l()),
                Prim::new(sb.exponents()[pj], sb.center(), sb.l()),
                sa.primitive_coeff(pi) * sb.primitive_coeff(pj),
                value,
                gradient,
                scratch,
            );
        }
    }
    len
}

#[cfg(test)]
pub(crate) fn pair_grad_overlap_ket_into(
    sa: &Shell,
    sb: &Shell,
    scratch: &mut os::Grad1eScratch,
    out: &mut Vec<f64>,
) -> usize {
    let len = pair_grad_overlap_bra_into(sa, sb, scratch, out);
    out[..len].iter_mut().for_each(|value| *value = -*value);
    len
}

#[cfg(test)]
pub(crate) fn pair_grad_kinetic_ket_into(
    sa: &Shell,
    sb: &Shell,
    scratch: &mut os::Grad1eScratch,
    out: &mut Vec<f64>,
) -> usize {
    let len = pair_grad_kinetic_bra_into(sa, sb, scratch, out);
    out[..len].iter_mut().for_each(|value| *value = -*value);
    len
}

#[cfg(test)]
pub(crate) fn pair_grad_kinetic_bra_into(
    sa: &Shell,
    sb: &Shell,
    scratch: &mut os::Grad1eScratch,
    out: &mut Vec<f64>,
) -> usize {
    pair_grad_direct_side_into(sa, sb, os::kinetic_grad_bra_into, scratch, out)
}

/// Contract the three Cartesian `int1e_ipkin` components for one shell pair
/// directly against its Cartesian AO-density tile.
fn pair_grad_kinetic_bra_contract(
    sa: &Shell,
    sb: &Shell,
    density: &[f64],
    scratch: &mut os::Grad1eScratch,
) -> [f64; 3] {
    debug_assert_eq!(density.len(), sa.n_cart() * sb.n_cart());
    let mut out = [0.0; 3];
    for pi in 0..sa.n_prim() {
        for pj in 0..sb.n_prim() {
            os::kinetic_grad_bra_contract(
                Prim::new(sa.exponents()[pi], sa.center(), sa.l()),
                Prim::new(sb.exponents()[pj], sb.center(), sb.l()),
                sa.primitive_coeff(pi) * sb.primitive_coeff(pj),
                density,
                &mut out,
                scratch,
            );
        }
    }
    out
}

/// Ket kinetic followed by ket overlap, packed as
/// `[T_x,T_y,T_z,S_x,S_y,S_z,cart_a,cart_b]`, sharing the larger recurrence
/// workspace for each primitive pair.
#[cfg(test)]
pub(crate) fn pair_grad_kinetic_overlap_ket_into(
    sa: &Shell,
    sb: &Shell,
    scratch: &mut os::Grad1eScratch,
    out: &mut Vec<f64>,
) -> usize {
    let ncart = sa.n_cart() * sb.n_cart();
    let component_len = 3 * ncart;
    let len = 2 * component_len;
    if out.len() < len {
        out.resize(len, 0.0);
    }
    out[..len].fill(0.0);
    let (kinetic, overlap) = out[..len].split_at_mut(component_len);
    for pi in 0..sa.n_prim() {
        for pj in 0..sb.n_prim() {
            os::kinetic_overlap_grad_bra_into(
                Prim::new(sa.exponents()[pi], sa.center(), sa.l()),
                Prim::new(sb.exponents()[pj], sb.center(), sb.l()),
                sa.primitive_coeff(pi) * sb.primitive_coeff(pj),
                kinetic,
                overlap,
                scratch,
            );
        }
    }
    kinetic.iter_mut().for_each(|value| *value = -*value);
    overlap.iter_mut().for_each(|value| *value = -*value);
    len
}

pub(crate) fn pair_grad_1e<F>(sa: &Shell, sb: &Shell, eval: F) -> ([Vec<f64>; 3], [Vec<f64>; 3])
where
    F: Fn(Prim, Prim, f64, &mut [f64]),
{
    let (la, lb) = (sa.l(), sb.l());
    let (na, nb) = (sa.n_cart(), sb.n_cart());
    let mut da: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; na * nb]);
    let mut db: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; na * nb]);
    let mut raised_a = vec![0.0; n_cart(la + 1) * nb];
    let mut lowered_a = (la > 0).then(|| vec![0.0; n_cart(la - 1) * nb]);
    let mut raised_b = vec![0.0; na * n_cart(lb + 1)];
    let mut lowered_b = (lb > 0).then(|| vec![0.0; na * n_cart(lb - 1)]);

    for pi in 0..sa.n_prim() {
        for pj in 0..sb.n_prim() {
            let alpha = sa.exponents()[pi];
            let beta = sb.exponents()[pj];
            let scale = sa.primitive_coeff(pi) * sb.primitive_coeff(pj);
            let (a, b) = (sa.center(), sb.center());

            // --- bra (center A): raise/lower la ---
            raised_a.fill(0.0);
            eval(
                Prim::new(alpha, a, la + 1),
                Prim::new(beta, b, lb),
                2.0 * alpha,
                &mut raised_a,
            );
            if let Some(lowered) = lowered_a.as_deref_mut() {
                lowered.fill(0.0);
                eval(
                    Prim::new(alpha, a, la - 1),
                    Prim::new(beta, b, lb),
                    1.0,
                    lowered,
                );
            }
            let (outer, inner) = pair_outer_inner(0, na, nb);
            for (axis, slot) in da.iter_mut().enumerate() {
                accumulate_center_derivative(
                    AxisDeriv {
                        l: la,
                        cart_axis: axis,
                        outer,
                        inner,
                    },
                    scale,
                    &raised_a,
                    lowered_a.as_deref(),
                    slot,
                );
            }

            // --- ket (center B): raise/lower lb ---
            raised_b.fill(0.0);
            eval(
                Prim::new(alpha, a, la),
                Prim::new(beta, b, lb + 1),
                2.0 * beta,
                &mut raised_b,
            );
            if let Some(lowered) = lowered_b.as_deref_mut() {
                lowered.fill(0.0);
                eval(
                    Prim::new(alpha, a, la),
                    Prim::new(beta, b, lb - 1),
                    1.0,
                    lowered,
                );
            }
            let (outer, inner) = pair_outer_inner(1, na, nb);
            for (axis, slot) in db.iter_mut().enumerate() {
                accumulate_center_derivative(
                    AxisDeriv {
                        l: lb,
                        cart_axis: axis,
                        outer,
                        inner,
                    },
                    scale,
                    &raised_b,
                    lowered_b.as_deref(),
                    slot,
                );
            }
        }
    }
    (da, db)
}

fn pair_grad_1e_side<F>(sa: &Shell, sb: &Shell, position: usize, eval: &F) -> [Vec<f64>; 3]
where
    F: Fn(Prim, Prim, f64, &mut [f64]),
{
    debug_assert!(position < 2);
    let (la, lb) = (sa.l(), sb.l());
    let (na, nb) = (sa.n_cart(), sb.n_cart());
    let l = if position == 0 { la } else { lb };
    let mut derivative: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; na * nb]);
    let raised_na = if position == 0 { n_cart(la + 1) } else { na };
    let raised_nb = if position == 1 { n_cart(lb + 1) } else { nb };
    let lowered_na = if position == 0 {
        n_cart(la.saturating_sub(1))
    } else {
        na
    };
    let lowered_nb = if position == 1 {
        n_cart(lb.saturating_sub(1))
    } else {
        nb
    };
    let mut raised = vec![0.0; raised_na * raised_nb];
    let mut lowered = (l > 0).then(|| vec![0.0; lowered_na * lowered_nb]);
    let (outer, inner) = pair_outer_inner(position, na, nb);

    for pi in 0..sa.n_prim() {
        for pj in 0..sb.n_prim() {
            let alpha = sa.exponents()[pi];
            let beta = sb.exponents()[pj];
            let scale = sa.primitive_coeff(pi) * sb.primitive_coeff(pj);
            raised.fill(0.0);
            if position == 0 {
                eval(
                    Prim::new(alpha, sa.center(), la + 1),
                    Prim::new(beta, sb.center(), lb),
                    2.0 * alpha,
                    &mut raised,
                );
            } else {
                eval(
                    Prim::new(alpha, sa.center(), la),
                    Prim::new(beta, sb.center(), lb + 1),
                    2.0 * beta,
                    &mut raised,
                );
            }
            if let Some(lowered) = lowered.as_deref_mut() {
                lowered.fill(0.0);
                if position == 0 {
                    eval(
                        Prim::new(alpha, sa.center(), la - 1),
                        Prim::new(beta, sb.center(), lb),
                        1.0,
                        lowered,
                    );
                } else {
                    eval(
                        Prim::new(alpha, sa.center(), la),
                        Prim::new(beta, sb.center(), lb - 1),
                        1.0,
                        lowered,
                    );
                }
            }
            for (axis, slot) in derivative.iter_mut().enumerate() {
                accumulate_center_derivative(
                    AxisDeriv {
                        l,
                        cart_axis: axis,
                        outer,
                        inner,
                    },
                    scale,
                    &raised,
                    lowered.as_deref(),
                    slot,
                );
            }
        }
    }
    derivative
}

/// The four center-derivative Cartesian blocks `[∂A, ∂B, ∂C, ∂D]` (each
/// `[x,y,z]`) of one ERI shell quartet. Each block is row-major
/// `n_cart(la)·n_cart(lb)·n_cart(lc)·n_cart(ld)`.
fn quartet_grad_eri(
    engine: Engine,
    sa: &Shell,
    sb: &Shell,
    sc: &Shell,
    sd: &Shell,
) -> [[Vec<f64>; 3]; 4] {
    quartet_grad_eri_with([sa, sb, sc, sd], |shells, pos| {
        eri_pos_blocks(engine, shells, pos)
    })
}

/// As [`quartet_grad_eri`], for the erf-attenuated kernel `erf(ω·r₁₂)/r₁₂`
/// (Rys engine only). The attenuation modifies only the 0th-order two-electron
/// kernel (`F_m → F_m^ω` via the per-primitive root/weight transform — ρ is
/// fixed within a primitive quartet, so `s = ω²/(ρ+ω²)` is a per-quartet
/// constant), while the center-derivative relation differentiates the basis
/// functions; the two therefore commute and the Coulomb derivative structure
/// is reused verbatim (Gill & Adamson, CPL **261**, 105 (1996); Ahlrichs,
/// PCCP **8**, 3072 (2006)).
fn quartet_grad_eri_erf(
    omega: f64,
    sa: &Shell,
    sb: &Shell,
    sc: &Shell,
    sd: &Shell,
) -> [[Vec<f64>; 3]; 4] {
    quartet_grad_eri_with([sa, sb, sc, sd], |shells, pos| {
        eri_pos_blocks_erf(shells, pos, omega)
    })
}

fn quartet_grad_eri_erfc(
    omega: f64,
    sa: &Shell,
    sb: &Shell,
    sc: &Shell,
    sd: &Shell,
) -> [[Vec<f64>; 3]; 4] {
    quartet_grad_eri_with([sa, sb, sc, sd], |shells, pos| {
        eri_pos_blocks_erfc(shells, pos, omega)
    })
}

/// Shared center-derivative combiner: applies the raise/lower relation to the
/// per-position `(raised, lowered)` blocks produced by `blocks`.
fn quartet_grad_eri_with<F>(shells: [&Shell; 4], blocks: F) -> [[Vec<f64>; 3]; 4]
where
    F: Fn([&Shell; 4], usize) -> (Vec<f64>, Option<Vec<f64>>),
{
    std::array::from_fn(|pos| {
        let (raised, lowered) = blocks(shells, pos);
        combine_center_derivative(shells, pos, &raised, lowered.as_deref())
    })
}

/// `[x, y, z]` center-derivative blocks of ERI index `pos`, combined from a
/// `2α`-weighted raised block and an optional lowered block at the quartet's
/// own Cartesian dimensions.
fn combine_center_derivative(
    shells: [&Shell; 4],
    pos: usize,
    raised: &[f64],
    lowered: Option<&[f64]>,
) -> [Vec<f64>; 3] {
    let dims = [
        shells[0].n_cart(),
        shells[1].n_cart(),
        shells[2].n_cart(),
        shells[3].n_cart(),
    ];
    let nblk = dims[0] * dims[1] * dims[2] * dims[3];
    let (outer, inner) = eri_outer_inner(pos, dims);
    let mut out: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; nblk]);
    for (axis, slot) in out.iter_mut().enumerate() {
        accumulate_center_derivative(
            AxisDeriv {
                l: shells[pos].l(),
                cart_axis: axis,
                outer,
                inner,
            },
            1.0,
            raised,
            lowered,
            slot,
        );
    }
    out
}

/// Coulomb center-derivative `[x, y, z]` blocks of a single ERI index `pos`
/// (engine-dispatched) — the per-position counterpart of [`quartet_grad_eri`],
/// used by the density-fitting gradients to differentiate only the **real**
/// centers of a dummy-bearing quartet.
fn quartet_grad_eri_pos(engine: Engine, shells: [&Shell; 4], pos: usize) -> [Vec<f64>; 3] {
    let (raised, lowered) = eri_pos_blocks(engine, shells, pos);
    combine_center_derivative(shells, pos, &raised, lowered.as_deref())
}

fn shell_ref<'a>(shell: &'a Shell, coefficients: &'a [f64]) -> ShellRef<'a> {
    ShellRef {
        center: shell.center(),
        l: shell.l(),
        exps: shell.exponents(),
        coeffs: coefficients,
    }
}

/// Contracted, `2α`-weighted **raised** block and the plain **lowered** block of
/// ERI index `pos`, used by [`quartet_grad_eri`]. Both already include the full
/// contraction over all four shells, so the combiner applies them with
/// `scale = 1`.
fn eri_pos_blocks(engine: Engine, shells: [&Shell; 4], pos: usize) -> (Vec<f64>, Option<Vec<f64>>) {
    let l = shells[pos].l();
    // Cartesian dims with index `pos` raised / lowered.
    let dims_with = |lp: usize| {
        let mut d = [
            shells[0].n_cart(),
            shells[1].n_cart(),
            shells[2].n_cart(),
            shells[3].n_cart(),
        ];
        d[pos] = n_cart(lp);
        d
    };
    let len_with = |lp: usize| {
        let d = dims_with(lp);
        d[0] * d[1] * d[2] * d[3]
    };

    let resolved = match engine {
        Engine::Auto => crate::integrals::select_engine(
            shells[0].l() + shells[1].l(),
            shells[2].l() + shells[3].l(),
            shells[0].n_prim() * shells[1].n_prim() * shells[2].n_prim() * shells[3].n_prim(),
        ),
        forced => forced,
    };

    let mut raised = vec![0.0; len_with(l + 1)];
    let mut lowered = (l > 0).then(|| vec![0.0; len_with(l - 1)]);

    match resolved {
        Engine::OsHgp => {
            // Build the (raised) block with `pos`'s contraction folding 2α per
            // primitive, and the (lowered) block with the plain contraction.
            let eff: Vec<Vec<f64>> = shells
                .iter()
                .map(|s| (0..s.n_prim()).map(|i| s.primitive_coeff(i)).collect())
                .collect();
            let raised_coeffs: Vec<f64> = (0..shells[pos].n_prim())
                .map(|i| shells[pos].primitive_coeff(i) * 2.0 * shells[pos].exponents()[i])
                .collect();

            os_eri_shifted(shells, pos, l + 1, &eff, &raised_coeffs, &mut raised);
            if let Some(lo) = lowered.as_mut() {
                os_eri_shifted(shells, pos, l - 1, &eff, &eff[pos], lo);
            }
        }
        _ => {
            // Rys: accumulate over primitive quartets, folding 2α into the
            // raised block's scale.
            rys_shifted(shells, pos, l + 1, true, None, &mut raised);
            if let Some(lo) = lowered.as_mut() {
                rys_shifted(shells, pos, l - 1, false, None, lo);
            }
        }
    }
    (raised, lowered)
}

/// As [`eri_pos_blocks`] for the erf-attenuated kernel — Rys engine only (the
/// attenuated quadrature transform lives there; see [`quartet_grad_eri_erf`]).
fn eri_pos_blocks_erf(shells: [&Shell; 4], pos: usize, omega: f64) -> (Vec<f64>, Option<Vec<f64>>) {
    let l = shells[pos].l();
    let len_with = |lp: usize| {
        let mut d = [
            shells[0].n_cart(),
            shells[1].n_cart(),
            shells[2].n_cart(),
            shells[3].n_cart(),
        ];
        d[pos] = n_cart(lp);
        d[0] * d[1] * d[2] * d[3]
    };

    let mut raised = vec![0.0; len_with(l + 1)];
    rys_shifted(shells, pos, l + 1, true, Some(omega), &mut raised);
    let lowered = (l > 0).then(|| {
        let mut lo = vec![0.0; len_with(l - 1)];
        rys_shifted(shells, pos, l - 1, false, Some(omega), &mut lo);
        lo
    });
    (raised, lowered)
}

/// One OS/HGP contracted shell-quartet evaluation with shell `pos` at angular
/// momentum `lp` and contraction coefficients `pos_coeffs` (the other shells use
/// their effective coeffs `eff`). Accumulates into `out`.
fn os_eri_shifted(
    shells: [&Shell; 4],
    pos: usize,
    lp: usize,
    eff: &[Vec<f64>],
    pos_coeffs: &[f64],
    out: &mut [f64],
) {
    let make = |i: usize| {
        let s = shells[i];
        let (l, coeffs) = if i == pos {
            (lp, pos_coeffs)
        } else {
            (s.l(), eff[i].as_slice())
        };
        ShellRef {
            center: s.center(),
            l,
            exps: s.exponents(),
            coeffs,
        }
    };
    os_eri::coulomb_shell_into(make(0), make(1), make(2), make(3), out);
}

fn os_eri_shifted_erfc(
    shells: [&Shell; 4],
    pos: usize,
    lp: usize,
    eff: &[Vec<f64>],
    pos_coeffs: &[f64],
    omega: f64,
    out: &mut [f64],
) {
    let make = |i: usize| {
        let s = shells[i];
        let (l, coeffs) = if i == pos {
            (lp, pos_coeffs)
        } else {
            (s.l(), eff[i].as_slice())
        };
        ShellRef {
            center: s.center(),
            l,
            exps: s.exponents(),
            coeffs,
        }
    };
    os_eri::erfc_shell_into(make(0), make(1), make(2), make(3), omega, out);
}

fn eri_pos_blocks_erfc(
    shells: [&Shell; 4],
    pos: usize,
    omega: f64,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let l = shells[pos].l();
    let len_with = |lp: usize| {
        let mut d = [
            shells[0].n_cart(),
            shells[1].n_cart(),
            shells[2].n_cart(),
            shells[3].n_cart(),
        ];
        d[pos] = n_cart(lp);
        d[0] * d[1] * d[2] * d[3]
    };
    let eff: Vec<Vec<f64>> = shells
        .iter()
        .map(|s| (0..s.n_prim()).map(|i| s.primitive_coeff(i)).collect())
        .collect();
    let raised_coeffs: Vec<f64> = (0..shells[pos].n_prim())
        .map(|i| shells[pos].primitive_coeff(i) * 2.0 * shells[pos].exponents()[i])
        .collect();
    let mut raised = vec![0.0; len_with(l + 1)];
    os_eri_shifted_erfc(shells, pos, l + 1, &eff, &raised_coeffs, omega, &mut raised);
    let lowered = (l > 0).then(|| {
        let mut lo = vec![0.0; len_with(l - 1)];
        os_eri_shifted_erfc(shells, pos, l - 1, &eff, &eff[pos], omega, &mut lo);
        lo
    });
    (raised, lowered)
}

/// Rys per-primitive accumulation of the shell quartet with shell `pos` at
/// angular momentum `lp`; if `weight_2alpha`, fold `2·α_pos` into each primitive
/// quartet's scale (the raised block). `attenuation = None` is the Coulomb
/// kernel; `Some(ω)` the long-range `erf(ω·r₁₂)/r₁₂` kernel — the same
/// shifted-angular-momentum evaluation over the attenuated primitive engine
/// ([`rys::erf_coulomb_into`]; valid per primitive quartet since ρ, and hence
/// `s = ω²/(ρ+ω²)`, is fixed within it). Accumulates into `out`.
fn rys_shifted(
    shells: [&Shell; 4],
    pos: usize,
    lp: usize,
    weight_2alpha: bool,
    attenuation: Option<f64>,
    out: &mut [f64],
) {
    let lvals = [shells[0].l(), shells[1].l(), shells[2].l(), shells[3].l()];
    let np = [
        shells[0].n_prim(),
        shells[1].n_prim(),
        shells[2].n_prim(),
        shells[3].n_prim(),
    ];
    for pa in 0..np[0] {
        for pb in 0..np[1] {
            for pc in 0..np[2] {
                for pd in 0..np[3] {
                    let p = [pa, pb, pc, pd];
                    let mut scale = 1.0;
                    for i in 0..4 {
                        scale *= shells[i].primitive_coeff(p[i]);
                    }
                    if weight_2alpha {
                        scale *= 2.0 * shells[pos].exponents()[p[pos]];
                    }
                    let prim = |i: usize| {
                        let l = if i == pos { lp } else { lvals[i] };
                        Prim::new(shells[i].exponents()[p[i]], shells[i].center(), l)
                    };
                    match attenuation {
                        None => rys::coulomb_into(prim(0), prim(1), prim(2), prim(3), scale, out),
                        Some(omega) => rys::erf_coulomb_into(
                            prim(0),
                            prim(1),
                            prim(2),
                            prim(3),
                            omega,
                            scale,
                            out,
                        ),
                    }
                }
            }
        }
    }
}

/// Dot `block` (row-major over the four function-space component indices,
/// dims `n`) against the matching `gamma` slots at AO offsets `off` — the
/// contraction counterpart of [`add_block_eri`].
fn dot_block_eri(gamma: &[f64], nao: usize, off: [usize; 4], n: [usize; 4], block: &[f64]) -> f64 {
    let mut acc = 0.0;
    for a in 0..n[0] {
        for b in 0..n[1] {
            for c in 0..n[2] {
                for d in 0..n[3] {
                    let src = ((a * n[1] + b) * n[2] + c) * n[3] + d;
                    let i = off[0] + a;
                    let j = off[1] + b;
                    let k = off[2] + c;
                    let l = off[3] + d;
                    acc += gamma[((i * nao + j) * nao + k) * nao + l] * block[src];
                }
            }
        }
    }
    acc
}

fn dot_block_eri_coulomb_density(
    density: &[f64],
    nao: usize,
    off: [usize; 4],
    n: [usize; 4],
    block: &[f64],
) -> f64 {
    let mut acc = 0.0;
    for a in 0..n[0] {
        for b in 0..n[1] {
            let i = off[0] + a;
            let j = off[1] + b;
            let dij = density[i * nao + j];
            for c in 0..n[2] {
                for d in 0..n[3] {
                    let src = ((a * n[1] + b) * n[2] + c) * n[3] + d;
                    let k = off[2] + c;
                    let l = off[3] + d;
                    acc += 0.5 * dij * density[k * nao + l] * block[src];
                }
            }
        }
    }
    acc
}

fn add_coulomb_matrix_block(
    target: &mut [f64],
    density: &[f64],
    nao: usize,
    off: [usize; 4],
    n: [usize; 4],
    block: &[f64],
) {
    for a in 0..n[0] {
        let i = off[0] + a;
        for b in 0..n[1] {
            let j = off[1] + b;
            let mut value = 0.0;
            for c in 0..n[2] {
                let k = off[2] + c;
                for d in 0..n[3] {
                    let l = off[3] + d;
                    let src = ((a * n[1] + b) * n[2] + c) * n[3] + d;
                    value += block[src] * density[k * nao + l];
                }
            }
            target[i * nao + j] += value;
        }
    }
}

/// Dot a 3-center derivative block (row-major `[n_i, n_j, n_p]`, `P` fastest —
/// the trailing unit dummy dimension collapses away) against the matching
/// `gamma` slots of a row-major `[nao, nao, naux]` coefficient array.
fn dot_block_3c(
    gamma: &[f64],
    nao: usize,
    naux: usize,
    off: [usize; 3],
    n: [usize; 3],
    block: &[f64],
) -> f64 {
    let mut acc = 0.0;
    for a in 0..n[0] {
        for b in 0..n[1] {
            for p in 0..n[2] {
                let src = (a * n[1] + b) * n[2] + p;
                let g = ((off[0] + a) * nao + off[1] + b) * naux + off[2] + p;
                acc += gamma[g] * block[src];
            }
        }
    }
    acc
}

fn cart_coefficients(coefficients: &[f64], off: usize, shell: &Shell) -> Vec<f64> {
    let ncart = shell.n_cart();
    match shell_transform_ref(shell) {
        None => coefficients[off..off + ncart].to_vec(),
        Some(transform) => {
            let mut cart = vec![0.0; ncart];
            for function in 0..shell.n_func() {
                for component in 0..ncart {
                    cart[component] +=
                        transform[function * ncart + component] * coefficients[off + function];
                }
            }
            cart
        }
    }
}

fn cart_density(density: &[f64], nao: usize, off: [usize; 2], sa: &Shell, sb: &Shell) -> Vec<f64> {
    let mut cart = Vec::new();
    cart_density_into(&mut cart, density, nao, off, sa, sb);
    cart
}

fn cart_density_into(
    cart: &mut Vec<f64>,
    density: &[f64],
    nao: usize,
    off: [usize; 2],
    sa: &Shell,
    sb: &Shell,
) {
    let na = sa.n_cart();
    let nb = sb.n_cart();
    let ma = shell_transform_ref(sa);
    let mb = shell_transform_ref(sb);
    cart.resize(na * nb, 0.0);
    cart.fill(0.0);
    for a in 0..sa.n_func() {
        for b in 0..sb.n_func() {
            let d = density[(off[0] + a) * nao + off[1] + b];
            for ac in 0..na {
                let ca = ma.map_or((a == ac) as u8 as f64, |m| m[a * na + ac]);
                if ca == 0.0 {
                    continue;
                }
                for bc in 0..nb {
                    let cb = mb.map_or((b == bc) as u8 as f64, |m| m[b * nb + bc]);
                    cart[ac * nb + bc] += ca * cb * d;
                }
            }
        }
    }
}

fn dot_block_3c_cart(density: &[f64], coefficients: &[f64], n: [usize; 3], block: &[f64]) -> f64 {
    let mut acc = 0.0;
    for a in 0..n[0] {
        for b in 0..n[1] {
            let d = density[a * n[1] + b];
            for p in 0..n[2] {
                acc += d * coefficients[p] * block[(a * n[1] + b) * n[2] + p];
            }
        }
    }
    acc
}

fn contract_3c_axes(
    axes: &[Vec<f64>; 3],
    density: &[f64],
    coefficients: &[f64],
    n: [usize; 3],
) -> [f64; 3] {
    std::array::from_fn(|axis| dot_block_3c_cart(density, coefficients, n, &axes[axis]))
}

/// Dot a 2-center derivative block (row-major `[n_p, n_q]` — both unit dummy
/// dimensions collapse away) against the matching `gamma` slots of a row-major
/// `[naux, naux]` coefficient array.
fn dot_block_2c(gamma: &[f64], naux: usize, off: [usize; 2], n: [usize; 2], block: &[f64]) -> f64 {
    let mut acc = 0.0;
    for a in 0..n[0] {
        for b in 0..n[1] {
            acc += gamma[(off[0] + a) * naux + off[1] + b] * block[a * n[1] + b];
        }
    }
    acc
}

/// The first atom that witnesses `aux.atoms() != main.atoms()`: an atom present
/// in only one list, else the first positional (ordering) difference.
fn first_mismatched_atom(main: &[[f64; 3]], aux: &[[f64; 3]]) -> [f64; 3] {
    if let Some(c) = aux.iter().find(|c| !main.contains(c)) {
        return *c;
    }
    if let Some(c) = main.iter().find(|c| !aux.contains(c)) {
        return *c;
    }
    aux.iter()
        .zip(main)
        .find(|(x, y)| x != y)
        .map(|(x, _)| *x)
        .unwrap_or([f64::NAN; 3])
}

/// Where to scatter a derivative block: target `(atom, axis)` matrix and the
/// AO offsets of the block.
#[derive(Clone, Copy)]
struct Place1e {
    atom: usize,
    axis: usize,
    row_off: usize,
    col_off: usize,
}

/// Accumulate `factor · block` (row-major `na × nb`) into the `(atom, axis)`
/// matrix of `g` at `(row_off, col_off)`.
fn add_block_1e(g: &mut Gradient1e, p: Place1e, nb: usize, block: &[f64], factor: f64) {
    let nao = g.nao;
    let na = block.len() / nb;
    let mat = g.block_mut(p.atom, p.axis);
    for i in 0..na {
        for j in 0..nb {
            mat[(p.row_off + i) * nao + p.col_off + j] += factor * block[i * nb + j];
        }
    }
}

fn add_block_rect(
    gradient: &mut GradientRect,
    atom: usize,
    axis: usize,
    offsets: [usize; 2],
    dimensions: [usize; 2],
    block: &[f64],
    factor: f64,
) {
    debug_assert_eq!(block.len(), dimensions[0] * dimensions[1]);
    let ncol = gradient.ncol;
    let matrix = gradient.block_mut(atom, axis);
    for row in 0..dimensions[0] {
        for column in 0..dimensions[1] {
            matrix[(offsets[0] + row) * ncol + offsets[1] + column] +=
                factor * block[row * dimensions[1] + column];
        }
    }
}

/// Accumulate `block` (row-major over the four function-space component indices,
/// dims `n`) into the `(atom, axis)` tensor of `g` at AO offsets `off`.
fn add_block_eri(
    g: &mut GradientEri,
    atom: usize,
    axis: usize,
    off: [usize; 4],
    n: [usize; 4],
    block: &[f64],
) {
    let nao = g.nao;
    let nn = nao.pow(4);
    let base = (atom * 3 + axis) * nn;
    for a in 0..n[0] {
        for b in 0..n[1] {
            for c in 0..n[2] {
                for d in 0..n[3] {
                    let src = ((a * n[1] + b) * n[2] + c) * n[3] + d;
                    let i = off[0] + a;
                    let j = off[1] + b;
                    let k = off[2] + c;
                    let l = off[3] + d;
                    g.data[base + ((i * nao + j) * nao + k) * nao + l] += block[src];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixed_pair_ranges;

    #[test]
    fn fixed_pair_ranges_cover_each_pair_once() {
        let ranges = fixed_pair_ranges(130);
        assert_eq!(ranges.len(), 64);
        assert_eq!(ranges.first(), Some(&(0..2)));
        assert_eq!(ranges.last(), Some(&(127..130)));
        assert_eq!(
            ranges
                .iter()
                .flat_map(|range| range.clone())
                .collect::<Vec<_>>(),
            (0..130).collect::<Vec<_>>()
        );
    }
}
