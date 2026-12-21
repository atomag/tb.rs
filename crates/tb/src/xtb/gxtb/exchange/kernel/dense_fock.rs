#![cfg_attr(feature = "gxtb-audit", allow(dead_code))]
use super::*;
use crate::xtb::gxtb;
use crate::xtb::qvszp::MetricProductSupport;
use super::{hadamard::*, handoff::*, source_stage::*};

#[cfg(test)]
#[path = "dense_fock_memory_tests.rs"]
mod memory_tests;

#[cfg(feature = "gxtb-audit")]
use crate::xtb::gxtb::audit::binary::exchange::gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges;

/// Recovered shared `get_kfock` dense AO-cache contribution.
///
/// This source-tensor backed runtime wrapper runs the recovered source stage,
/// decoded global source producer, post-density_terms AO-cache mutation, and final
/// symmetrization. It produces the full `get_kfock` AO cache for one density
/// channel when supplied the binary-aligned one-center source tensor. Periodic
/// ownership enters through accepted overlap/density/charge state and the
/// zero shell-pair cache, not through a separate 3D constructor.
#[derive(Debug, Clone)]
pub struct GxtbKfockDenseFock {
    pub(crate) onecenter_shell_tensor: Array3<Real>,
    pub(crate) onecenter_shell_tensor_source: GxtbKfockOnecenterSource,
    pub(crate) live_shell_charges: Option<Array1<Real>>,
    pub(crate) live_cache_fields: Option<GxtbOnsiteExchangeCache>,
    pub(crate) live_rotational_shell_scales: Option<Array1<Real>>,
    live_charge_law: Option<Arc<OnsiteChargeLaw>>,
    pub(crate) parameter_table: Option<GxtbParameterTable>,
    pub(crate) gamma_exchange_truncation: Option<gxtb::GammaExchangeTruncation>,
    pub(crate) local_correction_scales: Option<GxtbKfockLocalCorrectionScales>,
    periodic_translation_blocks_active: bool,
    /// Monotone exact AO support shared by SCF energy/Fock and final KFOCK
    /// reverse replay. New density couplings merge blocks but never split
    /// them, so reuse cannot omit work required by a later state.
    exact_ao_support: Option<Arc<GxtbExactAoBlocks>>,
    /// The overlap is immutable within one SCF run. Unprepared diagnostics
    /// keep evaluation-local panels; begin_run establishes the reuse lifetime.
    reuse_overlap_products: bool,
    prepared_overlap_products: Option<(Arc<GxtbExactAoBlocks>, Arc<GxtbPreparedOverlap>)>,
    /// `nao^2` matrices recycled across this geometry's Fock builds.
    pub(crate) matrix_pool: GxtbMatrixPool,
}

#[derive(Debug)]
struct OnsiteChargeLaw {
    elements: Vec<mctc::io::Element>,
    shell_counts: Vec<usize>,
    shell_starts: Vec<usize>,
    ao_counts: Vec<usize>,
    neutral_lambda: Array3<Real>,
    charge_scale: Array2<Real>,
}

impl OnsiteChargeLaw {
    fn matches(&self, mol: &Structure, basis: &BasisSet) -> bool {
        mol.natoms == self.elements.len() && mol.elements == self.elements
            && basis.nsh == self.ao_counts.len() && basis.nao_sh == self.ao_counts
            && basis.nsh_at == self.shell_counts && basis.ish_at == self.shell_starts
    }
}

/// Fixed reference products and the onsite field tangent for one spin channel.
pub(crate) struct KfockResponseSources<'a> {
    pub(crate) reference: [ArrayView2<'a, Real>; 3],
    pub(crate) onsite: &'a GxtbKfockOnsiteFxInputVectors,
    pub(crate) lambda: ArrayView3<'a, Real>,
    pub(crate) rotational: &'a [Real],
    pub(crate) overlap_support: Option<&'a MetricProductSupport>,
    pub(crate) tangent_products: Option<(Array2<Real>, Array2<Real>)>,
    pub(crate) weights: &'a KfockResponseWeights,
}

/// Fixed-reference Hadamard maps for the three exchange clusters.
pub(crate) struct KfockResponseWeights {
    pub(crate) overlap_density: Array2<Real>,
    pub(crate) density_overlap: Array2<Real>,
    pub(crate) invariant: Array2<Real>,
}

impl KfockResponseWeights {
    pub(crate) fn invariant_source(&self, density: ArrayView2<'_, Real>) -> Array2<Real> {
        &self.invariant * &density
    }

    pub(crate) fn overlap_source(
        &self,
        overlap_density: ArrayView2<'_, Real>,
        density_overlap: ArrayView2<'_, Real>,
    ) -> Array2<Real> {
        let mut source = &self.overlap_density * &overlap_density;
        ndarray::Zip::from(&mut source)
            .and(&self.density_overlap)
            .and(density_overlap)
            .for_each(|target, &weight, &value| *target += weight * value);
        source
    }
}

impl KfockResponseSources<'_> {
    fn add_onsite(
        &self,
        target: &mut Array2<Real>,
        basis: &BasisSet,
        lambda_source: ArrayView2<'_, Real>,
        rotational_source: ArrayView2<'_, Real>,
    ) -> Result<()> {
        gxtb_onsite_fx_onecenter_tensor_hadamard_add(
            target, lambda_source, basis, self.lambda.view(), 0.5,
        )?;
        gxtb_onsite_ri_hadamard_add(target, rotational_source, basis, self.rotational, -2.0)
    }
}

pub(crate) struct KfockCacheSources {
    pub(crate) accumulator: Array2<Real>,
    pub(crate) invariant: Option<Array2<Real>>,
    pub(crate) sandwich: Array2<Real>,
    row_scale: Array1<Real>,
    diagonal: Array1<Real>,
    scalar: Array1<Real>,
    timing: Option<KfockCacheTiming>,
    overlap_products: Option<Arc<GxtbPreparedOverlap>>,
    retained: Option<RetainedProducts>,
}

/// Products kept for the gradient while the cache is lowered. The cluster-1
/// column DAXPY with `onsite_fx_density_column` is still pending.
struct RetainedProducts {
    density_overlap: Array2<Real>,
    half_overlap_density_overlap: Array2<Real>,
    onsite_fx_density_column: Array1<Real>,
    onsite_fx_density_overlap_diagonal: Array1<Real>,
}

/// Final-density products the molecular exchange nuclear gradient consumes.
/// The SCF energy evaluation of a density forms every one of them.
#[derive(Debug)]
pub(crate) struct KfockGradientProducts {
    /// `P*S`.
    pub(crate) density_overlap: Array2<Real>,
    /// `0.5*S*P*S`.
    pub(crate) half_overlap_density_overlap: Array2<Real>,
    /// Cluster-1 source plus `S*X` for the invariant Hadamard source `X`.
    pub(crate) first_product: Array2<Real>,
    pub(crate) onsite_fx_density_column: Array1<Real>,
    pub(crate) onsite_fx_density_overlap_diagonal: Array1<Real>,
}

struct KfockCacheTiming {
    started: crate::time::Instant,
    lowering: crate::time::Instant,
    products: f64,
    onsite: f64,
    invariant: f64,
    cluster1: f64,
    cluster2: f64,
}

impl KfockCacheSources {
    pub(crate) fn scalar(&self) -> ArrayView1<'_, Real> {
        self.scalar.view()
    }

    /// Finish the cache after all overlap products are in the sandwich.
    pub(crate) fn finish(
        self,
        overlap: ArrayView2<'_, Real>,
        basis: &BasisSet,
        nspin: usize,
        blocks: &GxtbExactAoBlocks,
        support: Option<&MetricProductSupport>,
        handoff: Option<ArrayView1<'_, Real>>,
        pool: &GxtbMatrixPool,
    ) -> Result<(Array2<Real>, Array1<Real>)> {
        self.finish_with_product(overlap, basis, nspin, blocks, support, handoff, pool, None)
    }

    /// Add the final overlap product and the row correction in one pass.
    /// Metric tangents and local periodic products already updated the sandwich.
    #[allow(clippy::too_many_arguments)]
    fn finish_with_product(
        mut self,
        overlap: ArrayView2<'_, Real>,
        basis: &BasisSet,
        nspin: usize,
        blocks: &GxtbExactAoBlocks,
        support: Option<&MetricProductSupport>,
        handoff: Option<ArrayView1<'_, Real>>,
        pool: &GxtbMatrixPool,
        right: Option<Array2<Real>>,
    ) -> Result<(Array2<Real>, Array1<Real>)> {
        pool.recycle(std::mem::take(&mut self.accumulator));
        if let Some(support) = support {
            debug_assert!(right.is_none());
            support.add_overlap_column_scale(
                self.sandwich.view_mut().reversed_axes(), overlap.t(), self.row_scale.view(), 0.5,
            );
        } else {
            blocks.scaled_row_daxpy(
                &mut self.sandwich, overlap, self.row_scale.view(), 0.5,
                right.as_ref().map(|matrix| matrix.view()),
            )?;
            if let Some(right) = right {
                pool.recycle(right);
            }
        }
        let scatter_indices = gxtb_kfock_default_ao_cache_scatter_indices(basis.nao)?;
        let target_len = self.sandwich.len();
        let target_slice = self.sandwich.as_slice_memory_order_mut().ok_or_else(|| {
            Error::InvalidInput(
                "compact g-xTB post-cluster3 cache must be contiguous".to_string(),
            )
        })?;
        let scatter = ArrayViewMut1::from_shape((target_len,), target_slice).map_err(|error| {
            Error::InvalidInput(format!("compact g-xTB post-cluster3 scatter view failed: {error}"))
        })?;
        gxtb_kfock_add_diagonal_scatter(scatter, self.diagonal.view(), &scatter_indices)?;
        let spin_scale = gxtb_get_kfock_spin_scale(nspin)?;
        if let Some(handoff) = handoff {
            blocks.symmetric_worker_update_with(&mut self.sandwich, spin_scale, pool, |mu, nu, value| {
                let weight = handoff[basis.ao2sh[mu]] + handoff[basis.ao2sh[nu]];
                value - 0.5 * overlap[[nu, mu]] * weight
            })?;
        } else {
            blocks.symmetric_worker_update(&mut self.sandwich, spin_scale, pool)?;
        }
        if let Some(timing) = self.timing {
            eprintln!(
                "DBG_GXTB_KFOCK_CACHE nao={} products_ms={:.6} onsite_ms={:.6} product_source_ms={:.6} cluster1_ms={:.6} cluster2_ms={:.6} lowering_ms={:.6} total_ms={:.6}",
                basis.nao,
                timing.products,
                timing.onsite,
                timing.invariant,
                timing.cluster1,
                timing.cluster2,
                timing.lowering.elapsed().as_secs_f64() * 1.0e3,
                timing.started.elapsed().as_secs_f64() * 1.0e3,
            );
        }
        Ok((self.sandwich, self.scalar))
    }
}

/// Source policy for the one-center exchange tensor used by the dense K-Fock runtime.
///
/// The variants describe runtime data semantics. Equation-number and binary-recovery
/// provenance belongs in the audit layer rather than in the production type system.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockOnecenterSource {
    /// Use an already materialized one-center tensor without live state refresh.
    FixedTensor,
    /// Refresh the one-center tensor from the current SCC shell charges.
    LiveShellCharges,
    /// Rebuild the one-center tensor from the current dual-density charge window.
    DualDensityChargeWindow,
}

#[cfg(feature = "webgpu")]
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct GxtbKfockDirectPreparedF32 {
    pub(crate) invariant_scale: Vec<f32>,
    pub(crate) local_correction_scale_fields: Vec<[f32; 2]>,
    pub(crate) onsite_lambda: Vec<f32>,
    pub(crate) resident_pair_base_sp: Vec<[f32; 2]>,
    pub(crate) resident_pair_prefactor: Vec<f32>,
    pub(crate) resident_ao_shell: Vec<u32>,
    pub(crate) resident_ao_coefficients: Vec<[f32; 2]>,
    pub(crate) shell_owner_local: Vec<[u32; 2]>,
    pub(crate) shell_ao_range: Vec<[u32; 2]>,
    pub(crate) charge_derivative: Vec<f32>,
    pub(crate) rotational_derivative: Vec<f32>,
    pub(crate) atom_count: usize,
    pub(crate) max_local_shells: usize,
    pub(crate) n: usize,
}

#[cfg(feature = "webgpu")]
impl GxtbKfockDirectPreparedF32 {
    /// Isolated SCF needs only topology here. The device constructs all pair
    /// and derivative fields from the original element tables.
    pub(crate) fn molecular(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        if structure.periodic != PeriodicBoundary::None || structure.natoms != structure.elements.len() {
            return Err(Error::InvalidInput("invalid isolated KFOCK structure".into()));
        }
        gxtb_kfock_validate_global_source_producer_inputs(structure, basis)?;
        let max_local_shells = molecular_shell_extent(structure.natoms, basis)?;
        let mut output = Self {
            n: basis.nao,
            atom_count: structure.natoms,
            max_local_shells,
            shell_owner_local: Vec::with_capacity(basis.nsh),
            shell_ao_range: Vec::with_capacity(basis.nsh),
            resident_ao_shell: vec![0; basis.nao],
            ..Self::default()
        };
        for (s, &atom) in basis.sh2at.iter().enumerate() {
            let start = basis.iao_sh[s];
            let count = basis.nao_sh[s];
            output.shell_owner_local.push([atom as u32, (s - basis.ish_at[atom]) as u32]);
            output.shell_ao_range.push([start as u32, count as u32]);
            output.resident_ao_shell[start..start + count].fill(s as u32);
        }
        Ok(output)
    }
}

#[cfg(feature = "webgpu")]
fn molecular_shell_extent(nat: usize, basis: &BasisSet) -> Result<usize> {
    let invalid = || Error::InvalidInput("invalid molecular KFOCK shell topology".into());
    if nat == 0 || basis.nao == 0 || basis.nao > u32::MAX as usize
        || basis.nsh > basis.nao || basis.nsh_at.len() != nat || basis.ish_at.len() != nat
        || basis.sh2at.len() != basis.nsh || basis.iao_sh.len() != basis.nsh
        || basis.nao_sh.len() != basis.nsh
    {
        return Err(invalid());
    }
    let mut shell = 0;
    let mut ao = 0usize;
    for (atom, &count) in basis.nsh_at.iter().enumerate() {
        if !(1..=4).contains(&count) || basis.ish_at[atom] != shell {
            return Err(invalid());
        }
        for _ in 0..count {
            if basis.sh2at.get(shell) != Some(&atom) || basis.iao_sh[shell] != ao
                || gxtb_get_gons_shell_angular_momentum(basis, shell)? > 3
            {
                return Err(invalid());
            }
            ao = ao.checked_add(basis.nao_sh[shell]).ok_or_else(invalid)?;
            shell += 1;
        }
    }
    if shell != basis.nsh || ao != basis.nao {
        return Err(invalid());
    }
    Ok(*basis.nsh_at.iter().max().ok_or_else(invalid)?)
}

#[cfg(feature = "webgpu")]
pub(crate) struct MolecularKfockTables {
    pub(crate) atoms: Vec<[u32; 4]>,
    pub(crate) shells: Vec<[u32; 4]>,
    pub(crate) constants: Vec<[f32; 2]>,
}

#[cfg(feature = "webgpu")]
impl MolecularKfockTables {
    /// The FloatFloat radial kernel reads eight global constants, four per atom,
    /// eight per shell and the lower triangle of the species radius table.
    pub(crate) fn pack(numbers: &[usize], basis: &BasisSet, max_local: usize) -> Result<Self> {
        use crate::xtb::gxtb_xtb_param_data as table;
        let invalid = || Error::InvalidInput("unsupported molecular exchange table entry".into());
        if molecular_shell_extent(numbers.len(), basis)? != max_local {
            return Err(invalid());
        }
        let mut atoms = Vec::with_capacity(numbers.len());
        let mut shells = Vec::with_capacity(basis.nsh);
        let mut species = Vec::new();
        let mut constants = Vec::with_capacity(8 + 4 * numbers.len() + 8 * basis.nsh);
        let mut pack = |value: Real| -> Result<()> {
            let hi = value as f32;
            let lo = (value - Real::from(hi)) as f32;
            if !hi.is_finite() || !lo.is_finite() {
                return Err(invalid());
            }
            constants.push([hi, lo]);
            Ok(())
        };
        for value in [
            MCTC_BOHR_PER_ANGSTROM, GXTB_BOCORR_DAMPING_STEEPNESS, GXTB_MFX_FOCK_EXCHANGE_FRACTION,
            GXTB_MFX_RANGE_SEPARATION, std::f64::consts::FRAC_2_SQRT_PI, GXTB_MFX_SCREENING_INTERCEPT,
            GXTB_MFX_SCREENING_REFERENCE_DISTANCE_SLOPE, GXTB_MFX_SAME_ATOM_SAME_SHELL_SCALE,
        ] {
            pack(value)?;
        }
        for (atom, &z) in numbers.iter().enumerate() {
            let element = gxtb_mfx_element_index(z).ok_or_else(invalid)?;
            if table::NSHELL[element] != basis.nsh_at[atom] {
                return Err(invalid());
            }
            let kind = species.iter().position(|&other| other == z).unwrap_or_else(|| {
                species.push(z);
                species.len() - 1
            });
            atoms.push([basis.ish_at[atom] as u32, basis.nsh_at[atom] as u32, kind as u32, 0]);
            pack(table::HUBBARD_PARAMETER[element])?;
            pack(gxtb_mfx_rvdw_scale(z)?)?;
            pack(table::FOCK_COEFFICIENT_SCALE[element])?;
            pack(table::FOCK_COEFFICIENT_RADIUS[element])?;
        }
        for (s, &atom) in basis.sh2at.iter().enumerate() {
            let z = numbers[atom];
            let local = s - basis.ish_at[atom];
            let (element, _) = gxtb_mfx_shell_index(z, local).ok_or_else(invalid)?;
            let l = gxtb_get_gons_shell_angular_momentum(basis, s)?;
            shells.push([atom as u32, local as u32, basis.iao_sh[s] as u32, basis.nao_sh[s] as u32]);
            pack(table::FOCK_SHELL_HUBBARD[element][local])?;
            let exponent = table::FOCK_AVERAGE_EXPONENT[element][local];
            if exponent != 1.0 && exponent != 2.0 {
                return Err(invalid());
            }
            pack(exponent)?;
            pack(GXTB_MFX_ANGULAR_HARDNESS_SCALE[local])?;
            pack(*table::FOCK_CHARGE_EXCHANGE_SCALE.get(l).ok_or_else(invalid)?)?;
            for source in 0..4 {
                if source < basis.nsh_at[atom] {
                    let rhs = gxtb_get_gons_shell_angular_momentum(basis, basis.ish_at[atom] + source)?;
                    pack(gxtb_onecenter_exchange_integral(z, l, rhs).ok_or_else(invalid)?)?;
                } else {
                    pack(0.0)?;
                }
            }
        }
        for (index, &z) in species.iter().enumerate() {
            for &other in &species[..=index] {
                pack(gxtb_mfx_vdw_pair_radius(z, other)?)?;
            }
        }
        Ok(Self { atoms, shells, constants })
    }
}

/// Spin-resolved AO-cache output from the dense K-Fock path.
///
/// The binary `get_kfock` dense replay is applied independently to the alpha and
/// beta density matrices.  This type keeps the two products separated so open
/// shell tests cannot accidentally collapse into a restricted density.
#[derive(Debug, Clone, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockSpinResolvedAoCache {
    pub alpha: Array2<Real>,
    pub beta: Array2<Real>,
}

/// Paper-named local-correction sources recovered for the finite `get_kfock` path.
///
/// The source families are the SI Eq. 153/159 density/overlap roles observed at
/// the helper callsites: cluster 1 uses `S*P`, cluster 2 uses `0.5*S*P*S`, and
/// cluster 3 uses `P`. The scale fields keep the SI Sec. 1.16 local correction
/// objects together: finite atom BO damping plus onsite-FX and onsite-RI tensors.
/// This is a replay/source contract; the table-backed combined exchange runtime
/// activates it through `GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT` when live shell charges are
/// available.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockLocalCorrectionSources {
    pub source_families: GxtbKfockSourceMatrices,
    pub local_correction_scales: GxtbKfockLocalCorrectionScales,
}

/// Recovered dense replay state for one density channel.
///
/// This keeps the onsite-RI/BO source bundle, Eq.153/159 source-producer planes,
/// pre-line-3220 source stage, dense product source, line-3220/3244 loop entry,
/// and post-density_terms AO-cache mutation inspectable as separate paper/binary
/// boundaries. The final Fock cache is
/// `cache_assembly.final_cache`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockDensityEvaluation {
    pub onsite_ri_bo_sources: GxtbKfockLocalCorrectionSources,
    /// Invariant shell-pair coefficients reused by every directional
    /// derivative of this density channel.
    pub parameter_table: GxtbParameterTable,
    /// Accepted-shell `get_gons` fields.  These depend on the converged qsh,
    /// not on the Cartesian direction, so rebuilding them in every kgrad
    /// callback was pure duplicate work.
    pub live_cache_fields: Option<GxtbOnsiteExchangeCache>,
    pub live_rotational_shell_scales: Option<Array1<Real>>,
    pub source_producer_source_family: GxtbKfockProductSources,
    pub source_stage: GxtbKfockSourceStage,
    pub dense_exchange_product_source: Array2<Real>,
    pub overlap_density_hadamard_source: Array2<Real>,
    pub sandwiched_density_hadamard_source: Array2<Real>,
    pub density_hadamard_source: Array2<Real>,
    pub source_accumulator_before_final_overlap: Array2<Real>,
    pub dense_exchange_loop_entry: Array2<Real>,
    pub cache_assembly: GxtbKfockCacheAssembly,
}

#[cfg(feature = "gxtb-audit")]
thread_local! {
    static GXTB_KFOCK_UNPREPARED_LIVE_SOURCE_BUILDS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static GXTB_KFOCK_DIRECTIONAL_PARAMETER_TABLE_BUILDS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static GXTB_KFOCK_LIVE_CACHE_DIRECTIONAL_BUILDS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static GXTB_KFOCK_DIRECTIONAL_FOCK_REPLAYS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(feature = "gxtb-audit")]
pub(crate) fn note_gxtb_kfock_unprepared_live_source_build() {
    GXTB_KFOCK_UNPREPARED_LIVE_SOURCE_BUILDS.with(|count| count.set(count.get() + 1));
}

#[cfg(all(test, feature = "gxtb-audit"))]
pub(crate) fn reset_gxtb_kfock_unprepared_live_source_build_count() {
    GXTB_KFOCK_UNPREPARED_LIVE_SOURCE_BUILDS.with(|count| count.set(0));
}

#[cfg(all(test, feature = "gxtb-audit"))]
pub(crate) fn gxtb_kfock_unprepared_live_source_build_count() -> usize {
    GXTB_KFOCK_UNPREPARED_LIVE_SOURCE_BUILDS.with(std::cell::Cell::get)
}

#[cfg(all(test, feature = "gxtb-audit"))]
pub(crate) fn reset_gxtb_kfock_directional_build_counts() {
    GXTB_KFOCK_DIRECTIONAL_PARAMETER_TABLE_BUILDS.with(|count| count.set(0));
    GXTB_KFOCK_LIVE_CACHE_DIRECTIONAL_BUILDS.with(|count| count.set(0));
}

#[cfg(feature = "gxtb-audit")]
pub(crate) fn note_gxtb_kfock_directional_parameter_table_build() {
    GXTB_KFOCK_DIRECTIONAL_PARAMETER_TABLE_BUILDS.with(|count| count.set(count.get() + 1));
}

#[cfg(feature = "gxtb-audit")]
pub(crate) fn note_gxtb_kfock_live_cache_directional_build() {
    GXTB_KFOCK_LIVE_CACHE_DIRECTIONAL_BUILDS.with(|count| count.set(count.get() + 1));
}

#[cfg(all(test, feature = "gxtb-audit"))]
pub(crate) fn gxtb_kfock_directional_build_counts() -> (usize, usize) {
    (
        GXTB_KFOCK_DIRECTIONAL_PARAMETER_TABLE_BUILDS.with(std::cell::Cell::get),
        GXTB_KFOCK_LIVE_CACHE_DIRECTIONAL_BUILDS.with(std::cell::Cell::get),
    )
}

#[cfg(all(test, feature = "gxtb-audit"))]
pub(crate) fn reset_gxtb_kfock_directional_fock_replay_count() {
    GXTB_KFOCK_DIRECTIONAL_FOCK_REPLAYS.with(|count| count.set(0));
}

#[cfg(feature = "gxtb-audit")]
pub(crate) fn note_gxtb_kfock_directional_fock_replay() {
    GXTB_KFOCK_DIRECTIONAL_FOCK_REPLAYS.with(|count| count.set(count.get() + 1));
}

#[cfg(all(test, feature = "gxtb-audit"))]
pub(crate) fn gxtb_kfock_directional_fock_replay_count() -> usize {
    GXTB_KFOCK_DIRECTIONAL_FOCK_REPLAYS.with(std::cell::Cell::get)
}

/// Build the finite released line-3220 product source for one density slice.
///
/// The finite x86 cluster-3 writer sequence starts from the all-element MFX
/// shell-pair source `gamma∘P`, then applies the two live `get_gons` local
/// corrections in call order: `0.5 * cache+0x1a0∘P` over same-atom shell
/// pairs and `-2 * cache+0x290∘P` over same-shell blocks. The subsequent
/// DAXPY does not mutate the product-source descriptor.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_invariant_product_source_from_shell_charges(
    structure: &Structure,
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<Array2<Real>> {
    #[cfg(feature = "gxtb-audit")]
    note_gxtb_kfock_unprepared_live_source_build();
    let parameter_table = gxtb_kfock_default_parameter_table(structure, basis)?;
    let onsite_cache =
        gxtb_onsite_exchange_cache_from_shell_charges(structure, basis, shell_charges)?;
    let rotational_shell_scales = gxtb_onsite_rotational_shell_scales(
        basis,
        onsite_cache.rotational_same_shell_scale.view(),
    )?;
    gxtb_kfock_invariant_product_source_from_prepared_fields(
        basis,
        density,
        &parameter_table,
        &onsite_cache,
        rotational_shell_scales.view(),
    )
}

fn gxtb_kfock_invariant_product_source_from_prepared_fields(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    parameter_table: &GxtbParameterTable,
    onsite_cache: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
) -> Result<Array2<Real>> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB invariant line-3220 product source",
        density,
        density,
    )?;
    let mut product_source = Array2::<Real>::zeros((basis.nao, basis.nao));
    gxtb_shell_hadamard_add(
        &mut product_source,
        density,
        basis,
        parameter_table.density.view(),
        1.0,
    )?;
    gxtb_onsite_fx_onecenter_tensor_hadamard_add(
        &mut product_source,
        density,
        basis,
        onsite_cache.charge_scaled_lambda.view(),
        0.5,
    )?;
    gxtb_onsite_ri_hadamard_add(
        &mut product_source,
        density,
        basis,
        rotational_shell_scales.as_slice().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB invariant cache+0x290 shell scales must be contiguous".to_string(),
            )
        })?,
        -2.0,
    )?;
    Ok(product_source)
}

/// Assemble the released invariant Hadamard source in one exact-support pass.
///
/// This is the same ordered shell -> onsite-FX -> onsite-RI accumulation as
/// the three captured helpers above.  The normal runtime has already validated
/// the prepared fields, so replaying three complete AO matrices (and six
/// complete finite-value scans) was duplicate work rather than theory.
pub(crate) fn gxtb_kfock_invariant_product_source_from_prepared_fields_in_blocks(
    basis: &BasisSet,
    source: ArrayView2<'_, Real>,
    parameter_table: &GxtbParameterTable,
    onsite_cache: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
    blocks: &GxtbExactAoBlocks,
) -> Result<Array2<Real>> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB blocked invariant line-3220 product source",
        source,
        source,
    )?;
    let mut product_source = Array2::<Real>::zeros((basis.nao, basis.nao));
    gxtb_kfock_write_invariant_source_in_blocks(
        &mut product_source,
        basis,
        parameter_table,
        onsite_cache,
        rotational_shell_scales,
        blocks,
        |mu, nu, _| source[[mu, nu]],
    )?;
    Ok(product_source)
}

/// Write the same ordered invariant Hadamard expression into an existing owner.
/// `source_value` selects an independent density or the entry being overwritten.
/// Exact-block products and new zeroed arrays have zero support outside the
/// visited blocks; callers retain that invariant when reusing their storage.
#[allow(clippy::too_many_arguments)]
fn gxtb_kfock_write_invariant_source_in_blocks(
    product_source: &mut Array2<Real>,
    basis: &BasisSet,
    parameter_table: &GxtbParameterTable,
    onsite_cache: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
    blocks: &GxtbExactAoBlocks,
    source_value: impl Fn(usize, usize, Real) -> Real + Sync,
) -> Result<()> {
    if product_source.dim() != (basis.nao, basis.nao) {
        return Err(Error::InvalidInput(
            "g-xTB invariant source destination has the wrong shape".into(),
        ));
    }
    let expected_tensor = (
        basis.nsh_at.iter().copied().max().unwrap_or(0),
        basis.nsh_at.iter().copied().max().unwrap_or(0),
        basis.nsh_at.len(),
    );
    if parameter_table.density.dim() != (basis.nsh, basis.nsh)
        || onsite_cache.charge_scaled_lambda.dim() != expected_tensor
        || rotational_shell_scales.len() != basis.nsh
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB blocked invariant source has parameter/cache shapes {:?}, {:?}, and {}, expected ({}, {}), {:?}, and {}",
            parameter_table.density.dim(),
            onsite_cache.charge_scaled_lambda.dim(),
            rotational_shell_scales.len(),
            basis.nsh,
            basis.nsh,
            expected_tensor,
            basis.nsh,
        )));
    }

    blocks.par_rows_mut(product_source, |mu, columns, row| {
        let row_shell = basis.ao2sh[mu];
        let row_atom = basis.sh2at[row_shell];
        for &nu in columns {
            let source_value = source_value(mu, nu, row[nu]);
            if source_value == 0.0 {
                // Recycled PS may be nonzero where the density is exactly zero.
                row[nu] = 0.0;
                continue;
            }
            let col_shell = basis.ao2sh[nu];
            let col_atom = basis.sh2at[col_shell];
            let mut value = parameter_table.density[[row_shell, col_shell]] * source_value;
            if row_atom == col_atom {
                let local_row = row_shell - basis.ish_at[row_atom];
                let local_col = col_shell - basis.ish_at[col_atom];
                value += 0.5
                    * onsite_cache.charge_scaled_lambda[[local_row, local_col, row_atom]]
                    * source_value;
            }
            if row_shell == col_shell {
                value += -2.0 * rotational_shell_scales[row_shell] * source_value;
            }
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB blocked invariant source ({mu},{nu}) is invalid: {value}"
                )));
            }
            row[nu] = value;
        }
        Ok(())
    })
}

/// Finish the cluster-1 accumulator of a retained cache and form the
/// gradient's `C1 + S*X` in one pass. `accumulator` holds `C1`, `first`
/// holds `S*X`. The accumulator gets the pending column DAXPY on the exact
/// blocks and then `0.5*S*X`, element by element in the order of the
/// unretained path, so the cache keeps its bits.
fn fuse_retained_accumulator(
    blocks: &GxtbExactAoBlocks,
    accumulator: &mut Array2<Real>,
    first: &mut Array2<Real>,
    overlap: ArrayView2<'_, Real>,
    column_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    const PREFACTOR: Real = 0.25;
    if overlap.dim() != (blocks.nao, blocks.nao) || column_scales.len() != blocks.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB retained KFOCK accumulator needs a ({0},{0}) overlap and {0} column scales",
            blocks.nao
        )));
    }
    if let Some(index) = column_scales
        .iter()
        .position(|&scale| !scale.is_finite() || !(PREFACTOR * scale).is_finite())
    {
        return Err(Error::Numerical(format!(
            "g-xTB exact AO block column DAXPY scale {index} is invalid: {}",
            column_scales[index]
        )));
    }
    blocks.par_rows_mut_n([accumulator, first], |row, columns, [accumulator, first]| {
        // Both products are zero outside the joint support.
        for &col in columns {
            let (cluster1, overlap_invariant) = (accumulator[col], first[col]);
            let value = cluster1 + PREFACTOR * column_scales[col] * overlap[[row, col]];
            accumulator[col] = value + overlap_invariant * 0.5;
            first[col] = cluster1 + overlap_invariant;
        }
        Ok(())
    })
}

/// Build only the live onsite-FX/onsite-RI part of a KFOCK Hadamard cluster.
///
/// Released periodic `get_kfock` keeps its shell-pair cache at `cache+0x140`
/// identically zero. The global MFX source is still assembled by the later
/// DSYMM/DGEMM path, while each of the three Hadamard clusters retains the
/// live `cache+0x1a0` and `cache+0x290` local corrections. Keeping this as a
/// separate constructor prevents the periodic zero cache from deleting the
/// actual dense MFX owner.
pub(crate) fn gxtb_kfock_local_product_source_from_prepared_fields(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    onsite_cache: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
) -> Result<Array2<Real>> {
    validate_ofx_matrix_inputs(basis, "g-xTB local KFOCK Hadamard source", density, density)?;
    let mut product_source = Array2::<Real>::zeros((basis.nao, basis.nao));
    gxtb_onsite_fx_onecenter_tensor_hadamard_add(
        &mut product_source,
        density,
        basis,
        onsite_cache.charge_scaled_lambda.view(),
        0.5,
    )?;
    gxtb_onsite_ri_hadamard_add(
        &mut product_source,
        density,
        basis,
        rotational_shell_scales.as_slice().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB local KFOCK cache+0x290 shell scales must be contiguous".to_string(),
            )
        })?,
        -2.0,
    )?;
    Ok(product_source)
}

/// Block-aware form of the periodic local KFOCK Hadamard source.
///
/// Periodic `cache+0x140` shell-pair fields are exactly zero. Only the
/// same-atom onsite-FX and same-shell onsite-RI fields remain, so this loop is
/// the exact compact counterpart of
/// `gxtb_kfock_local_product_source_from_prepared_fields`.
#[cfg(all(test, feature = "gxtb-audit"))]
pub(crate) fn gxtb_kfock_local_product_source_from_prepared_fields_in_blocks(
    basis: &BasisSet,
    source: ArrayView2<'_, Real>,
    onsite_cache: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
    blocks: &GxtbExactAoBlocks,
) -> Result<Array2<Real>> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB blocked local KFOCK Hadamard source",
        source,
        source,
    )?;
    if rotational_shell_scales.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB blocked local KFOCK shell-scale length {} does not match {} shells",
            rotational_shell_scales.len(),
            basis.nsh,
        )));
    }
    let expected_tensor = (
        basis.nsh_at.iter().copied().max().unwrap_or(0),
        basis.nsh_at.iter().copied().max().unwrap_or(0),
        basis.nsh_at.len(),
    );
    if onsite_cache.charge_scaled_lambda.dim() != expected_tensor {
        return Err(Error::InvalidInput(format!(
            "g-xTB blocked local KFOCK onsite tensor shape {:?} does not match {:?}",
            onsite_cache.charge_scaled_lambda.dim(),
            expected_tensor,
        )));
    }

    let mut product_source = Array2::<Real>::zeros((basis.nao, basis.nao));
    blocks.for_each_pair(|mu, nu| {
        let source_value = source[[mu, nu]];
        if source_value == 0.0 {
            return Ok(());
        }
        let row_shell = basis.ao2sh[mu];
        let col_shell = basis.ao2sh[nu];
        let row_atom = basis.sh2at[row_shell];
        let col_atom = basis.sh2at[col_shell];
        let mut value = 0.0;
        if row_atom == col_atom {
            let local_row = row_shell - basis.ish_at[row_atom];
            let local_col = col_shell - basis.ish_at[col_atom];
            value += 0.5
                * onsite_cache.charge_scaled_lambda[[local_row, local_col, row_atom]]
                * source_value;
        }
        if row_shell == col_shell {
            value += -2.0 * rotational_shell_scales[row_shell] * source_value;
        }
        if !value.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB blocked local source ({mu},{nu}) is invalid: {value}"
            )));
        }
        product_source[[mu, nu]] = value;
        Ok(())
    })?;
    Ok(product_source)
}

fn gxtb_kfock_atom_ao_range(basis: &BasisSet, atom: usize) -> Result<(usize, usize)> {
    if atom >= basis.nsh_at.len() || basis.nsh_at[atom] == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB local KFOCK atom {atom} has no basis shells"
        )));
    }
    let first_shell = basis.ish_at[atom];
    let last_shell = first_shell + basis.nsh_at[atom] - 1;
    let start = basis.iao_sh[first_shell];
    let end = basis.iao_sh[last_shell] + basis.nao_sh[last_shell];
    if end > basis.nao
        || basis.ao2at[start..end]
            .iter()
            .any(|&mapped_atom| mapped_atom != atom)
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB local KFOCK atom {atom} has a noncontiguous AO range"
        )));
    }
    Ok((start, end))
}

fn validate_gxtb_kfock_local_product_fields(
    basis: &BasisSet,
    source: ArrayView2<'_, Real>,
    onsite_cache: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    validate_ofx_matrix_inputs(basis, "g-xTB local KFOCK Hadamard source", source, source)?;
    if rotational_shell_scales.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB local KFOCK shell-scale length {} does not match {} shells",
            rotational_shell_scales.len(),
            basis.nsh,
        )));
    }
    let max_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    let expected_tensor = (max_shells, max_shells, basis.nsh_at.len());
    if onsite_cache.charge_scaled_lambda.dim() != expected_tensor {
        return Err(Error::InvalidInput(format!(
            "g-xTB local KFOCK onsite tensor shape {:?} does not match {:?}",
            onsite_cache.charge_scaled_lambda.dim(),
            expected_tensor,
        )));
    }
    Ok(())
}

fn fill_gxtb_kfock_local_product_atom_block(
    mut target: ArrayViewMut2<'_, Real>,
    basis: &BasisSet,
    atom: usize,
    start: usize,
    source: ArrayView2<'_, Real>,
    onsite_cache: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    let size = target.nrows();
    if target.ncols() != size || source.nrows() < start + size || source.ncols() < start + size {
        return Err(Error::InvalidInput(
            "g-xTB local KFOCK atom block has inconsistent dimensions".to_string(),
        ));
    }
    let first_shell = basis.ish_at[atom];
    for local_mu in 0..size {
        let mu = start + local_mu;
        let row_shell = basis.ao2sh[mu];
        let local_row_shell = row_shell - first_shell;
        for local_nu in 0..size {
            let nu = start + local_nu;
            let source_value = source[[mu, nu]];
            let col_shell = basis.ao2sh[nu];
            let local_col_shell = col_shell - first_shell;
            let mut value = 0.5
                * onsite_cache.charge_scaled_lambda[[local_row_shell, local_col_shell, atom]]
                * source_value;
            if row_shell == col_shell {
                value += -2.0 * rotational_shell_scales[row_shell] * source_value;
            }
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB local KFOCK atom-block source ({mu},{nu}) is invalid: {value}"
                )));
            }
            target[[local_mu, local_nu]] = value;
        }
    }
    Ok(())
}

/// Convert a dense source matrix in place to its exact periodic local
/// onsite-FX/onsite-RI Hadamard source.  Off-atom entries become exact zero;
/// same-atom entries are transformed from their original value before it is
/// overwritten.
pub(crate) fn gxtb_kfock_transform_to_local_product_source_in_place(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    onsite_cache: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    validate_gxtb_kfock_local_product_fields(
        basis,
        target.view(),
        onsite_cache,
        rotational_shell_scales,
    )?;
    for mu in 0..basis.nao {
        let row_shell = basis.ao2sh[mu];
        let row_atom = basis.sh2at[row_shell];
        let local_row_shell = row_shell - basis.ish_at[row_atom];
        for nu in 0..basis.nao {
            let source_value = target[[mu, nu]];
            let col_shell = basis.ao2sh[nu];
            let col_atom = basis.sh2at[col_shell];
            if row_atom != col_atom {
                target[[mu, nu]] = 0.0;
                continue;
            }
            let local_col_shell = col_shell - basis.ish_at[row_atom];
            let mut value = 0.5
                * onsite_cache.charge_scaled_lambda[[local_row_shell, local_col_shell, row_atom]]
                * source_value;
            if row_shell == col_shell {
                value += -2.0 * rotational_shell_scales[row_shell] * source_value;
            }
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB in-place local KFOCK source ({mu},{nu}) is invalid: {value}"
                )));
            }
            target[[mu, nu]] = value;
        }
    }
    Ok(())
}

/// Accumulate `prefactor * overlap * B_local` without materializing the full
/// block-diagonal `B_local` or invoking a full cubic GEMM.
///
/// Each atom block has at most the number of AOs on one center, so the exact
/// product is evaluated as independent `nao x f_A` by `f_A x f_A` updates:
///
/// ```text
/// (S B)[:, A] = S[:, A] B_A.
/// ```
///
/// This changes the work from `O(nao^3)` to
/// `O(nao * sum_A f_A^2)` and removes one `nao x nao` source allocation.
pub(crate) fn gxtb_kfock_accumulate_overlap_local_product_source(
    target: &mut Array2<Real>,
    overlap: ArrayView2<'_, Real>,
    basis: &BasisSet,
    source: ArrayView2<'_, Real>,
    onsite_cache: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    validate_gxtb_kfock_local_product_fields(basis, source, onsite_cache, rotational_shell_scales)?;
    if overlap.dim() != (basis.nao, basis.nao) || target.dim() != (basis.nao, basis.nao) {
        return Err(Error::InvalidInput(
            "g-xTB local KFOCK overlap product has inconsistent dimensions".to_string(),
        ));
    }
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB local KFOCK overlap prefactor is invalid: {prefactor}"
        )));
    }

    let mut ranges = Vec::with_capacity(basis.nsh_at.len());
    let mut max_size = 0usize;
    for atom in 0..basis.nsh_at.len() {
        let range = gxtb_kfock_atom_ao_range(basis, atom)?;
        max_size = max_size.max(range.1 - range.0);
        ranges.push(range);
    }
    let mut local_source = Array2::<Real>::zeros((max_size, max_size));
    for (atom, &(start, end)) in ranges.iter().enumerate() {
        let size = end - start;
        let mut block = local_source.slice_mut(s![0..size, 0..size]);
        fill_gxtb_kfock_local_product_atom_block(
            block.view_mut(),
            basis,
            atom,
            start,
            source,
            onsite_cache,
            rotational_shell_scales,
        )?;
        crate::blas::gemm_update_into(
            overlap.slice(s![.., start..end]),
            block.view(),
            target.slice_mut(s![.., start..end]),
            prefactor,
            1.0,
        )
        .map_err(|error| {
            Error::Linalg(format!(
                "g-xTB local KFOCK atom-block overlap product failed: {error}"
            ))
        })?;
    }
    Ok(())
}

/// Build the complete released cluster-1 Hadamard scratch.
///
/// The x86 helper sequence owns two source orientations at this boundary:
/// shell, atom-BO, and onsite-RI consume `S*P`, while onsite-FX reads the
/// transposed local blocks, represented here as `P*S`. This distinction is
/// invisible for the symmetric cluster-3 density but is required for exact
/// cluster-1 parity, including d-shell systems.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_cluster1_product_source_from_shell_charges(
    structure: &Structure,
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<Array2<Real>> {
    #[cfg(feature = "gxtb-audit")]
    note_gxtb_kfock_unprepared_live_source_build();
    let overlap_density = overlap.dot(&density);
    let density_overlap = density.dot(&overlap);
    let parameter_table = gxtb_kfock_default_parameter_table(structure, basis)?;
    let local_correction_scale_fields =
        GxtbKfockLocalCorrectionScales::from_gxtb_tables(structure, basis)?;
    let onsite_cache =
        gxtb_onsite_exchange_cache_from_shell_charges(structure, basis, shell_charges)?;
    let rotational_shell_scales = gxtb_onsite_rotational_shell_scales(
        basis,
        onsite_cache.rotational_same_shell_scale.view(),
    )?;
    gxtb_kfock_overlap_density_source_from_prepared_fields(
        basis,
        overlap_density.view(),
        density_overlap.view(),
        &parameter_table,
        &local_correction_scale_fields,
        &onsite_cache,
        rotational_shell_scales.view(),
        structure.periodic,
    )
}

#[allow(clippy::too_many_arguments)]
fn gxtb_kfock_overlap_density_source_from_prepared_fields(
    basis: &BasisSet,
    overlap_density: ArrayView2<'_, Real>,
    density_overlap: ArrayView2<'_, Real>,
    parameter_table: &GxtbParameterTable,
    local_correction_scale_fields: &GxtbKfockLocalCorrectionScales,
    onsite_cache: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
    periodic: PeriodicBoundary,
) -> Result<Array2<Real>> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB complete cluster-1 product source",
        overlap_density,
        density_overlap,
    )?;
    let mut product_source = Array2::<Real>::zeros((basis.nao, basis.nao));
    if matches!(periodic, PeriodicBoundary::None | PeriodicBoundary::Bulk) {
        gxtb_shell_hadamard_add(
            &mut product_source,
            overlap_density,
            basis,
            parameter_table.density.view(),
            1.0,
        )?;
        gxtb_atom_hadamard_add(
            &mut product_source,
            overlap_density,
            basis,
            local_correction_scale_fields
                .atom_bond_order_damping_matrix
                .view(),
            -4.0,
        )?;
    }
    gxtb_onsite_fx_onecenter_tensor_hadamard_add(
        &mut product_source,
        density_overlap,
        basis,
        onsite_cache.charge_scaled_lambda.view(),
        0.5,
    )?;
    gxtb_onsite_ri_hadamard_add(
        &mut product_source,
        overlap_density,
        basis,
        rotational_shell_scales.as_slice().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB cluster-1 cache+0x290 shell scales must be contiguous".to_string(),
            )
        })?,
        -2.0,
    )?;
    Ok(product_source)
}

/// Assemble the captured cluster-1 source in one exact-support pass.
///
/// The arithmetic order remains shell -> atom-BO -> onsite-FX -> onsite-RI,
/// matching the four independently tested helpers used by the diagnostic
/// replay while avoiding four full target/source validation traversals.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gxtb_kfock_overlap_density_source_from_prepared_fields_in_blocks(
    basis: &BasisSet,
    overlap_density: ArrayView2<'_, Real>,
    density_overlap: ArrayView2<'_, Real>,
    parameter_table: &GxtbParameterTable,
    local_correction_scale_fields: &GxtbKfockLocalCorrectionScales,
    onsite_cache: &GxtbOnsiteExchangeCache,
    rotational_shell_scales: ArrayView1<'_, Real>,
    periodic: PeriodicBoundary,
    blocks: &GxtbExactAoBlocks,
    pool: &GxtbMatrixPool,
) -> Result<Array2<Real>> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB blocked complete cluster-1 product source",
        overlap_density,
        density_overlap,
    )?;
    let mut product_source = blocks.block_destination(pool);
    let molecular_terms = matches!(periodic, PeriodicBoundary::None | PeriodicBoundary::Bulk);
    blocks.par_rows_mut(&mut product_source, |mu, columns, row| {
        let row_shell = basis.ao2sh[mu];
        let row_atom = basis.sh2at[row_shell];
        for &nu in columns {
            let sp_value = overlap_density[[mu, nu]];
            let ps_value = density_overlap[[mu, nu]];
            if sp_value == 0.0 && ps_value == 0.0 {
                row[nu] = 0.0;
                continue;
            }
            let col_shell = basis.ao2sh[nu];
            let col_atom = basis.sh2at[col_shell];
            let mut value = 0.0;
            if molecular_terms {
                value += parameter_table.density[[row_shell, col_shell]] * sp_value;
                value += -4.0
                    * local_correction_scale_fields.atom_bond_order_damping_matrix
                        [[row_atom, col_atom]]
                    * sp_value;
            }
            if row_atom == col_atom {
                let local_row = row_shell - basis.ish_at[row_atom];
                let local_col = col_shell - basis.ish_at[col_atom];
                value += 0.5
                    * onsite_cache.charge_scaled_lambda[[local_row, local_col, row_atom]]
                    * ps_value;
            }
            if row_shell == col_shell {
                value += -2.0 * rotational_shell_scales[row_shell] * sp_value;
            }
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB blocked cluster-1 source ({mu},{nu}) is invalid: {value}"
                )));
            }
            row[nu] = value;
        }
        Ok(())
    })?;
    Ok(product_source)
}

/// Build the recovered onsite-RI/BO source bundle from paper-level inputs.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_onsite_ri_bo_replay_sources_from_density_overlap(
    structure: &Structure,
    basis: &BasisSet,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
) -> Result<GxtbKfockLocalCorrectionSources> {
    let source_families =
        gxtb_kfock_hadamard_sources_from_density_overlap(density_spin_slice, overlap)?;
    let local_correction_scales =
        GxtbKfockLocalCorrectionScales::from_gxtb_tables(structure, basis)?;
    Ok(GxtbKfockLocalCorrectionSources {
        source_families,
        local_correction_scales,
    })
}

/// Build the recovered SI Eq.155/159 onsite-FX one-center source tensor.
///
/// `Lambda0` stays the fixed SI Eq.155 one-center table. The runtime
/// charge-channel shell source scales each source-shell column by
/// `alpha * Lambda0 * (1 - pg_fock_kq * q_shell)`, matching the recovered
/// `get_onsite_kmatrix_ -> get_gons_` producer consumed by `get_kfock`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges(
    structure: &Structure,
    basis: &BasisSet,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<Array3<Real>> {
    let tensors = gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges(
        structure,
        basis,
        shell_charges,
    )?;
    Ok(tensors.source_charge_scaled_lambda)
}

/// Build the recovered SI Eq.155/159 one-center source tensor from an Eq.156 source window.
///
/// This is the paper-led replacement for scalar shell-charge compatibility lowering.  It
/// constructs the Eq.156 dual density from the AO density and overlap, projects
/// it onto all atom-local target/source shell pairs, and then feeds that
/// target-shell-resolved window into the recovered `get_gons` Eq.155/159
/// producer.
pub fn gxtb_kfock_charge_scaled_onecenter_tensor_from_dual_density(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<Array3<Real>> {
    let source_window = gxtb_ofx_dual_density_charge_source_window(basis, overlap, density)?;
    let tensors = gxtb_onsite_source_tensors_from_charge_window(
        structure,
        basis,
        source_window.shell_pair_charge_window.view(),
    )?;
    Ok(tensors.source_charge_scaled_lambda)
}

/// Build the recovered Eq.155/159 tensors and keep the Eq.156 producer diagnostics visible.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_eq156_get_gons_source_window_and_onecenter_tensor(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<(GxtbOfxDualDensityChargeWindow, Array3<Real>)> {
    let source_window = gxtb_ofx_dual_density_charge_source_window(basis, overlap, density)?;
    let tensors = gxtb_onsite_source_tensors_from_charge_window(
        structure,
        basis,
        source_window.shell_pair_charge_window.view(),
    )?;
    Ok((source_window, tensors.source_charge_scaled_lambda))
}

impl GxtbKfockDenseFock {
    pub fn from_onecenter_shell_tensor(onecenter_shell_tensor: Array3<Real>) -> Result<Self> {
        let shape = onecenter_shell_tensor.dim();
        if shape.0 == 0 || shape.1 == 0 || shape.2 == 0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock one-center tensor must be non-empty, got {shape:?}"
            )));
        }
        for ((local_target, local_source, atom), value) in onecenter_shell_tensor.indexed_iter() {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock one-center tensor ({local_target},{local_source},{atom}) must be finite, got {value}"
                )));
            }
        }
        Ok(Self {
            onecenter_shell_tensor,
            onecenter_shell_tensor_source: GxtbKfockOnecenterSource::FixedTensor,
            live_shell_charges: None,
            live_cache_fields: None,
            live_rotational_shell_scales: None,
            live_charge_law: None,
            parameter_table: None,
            gamma_exchange_truncation: None,
            local_correction_scales: None,
            periodic_translation_blocks_active: false,
            exact_ao_support: None,
            reuse_overlap_products: false,
            prepared_overlap_products: None,
            matrix_pool: GxtbMatrixPool::default(),
        })
    }

    /// Build the table-derived one-center source candidate for diagnostics.
    ///
    /// This keeps the recovered `Lambda0` table projection visible at the
    /// finite `get_kfock` boundary, but it is not the binary-live onsite-FX
    /// `x6` producer used by the active SCC runtime. Production construction
    /// uses `from_gxtb_tables_with_live_shell_charges`.
    pub fn from_gxtb_tables(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        Self::from_gxtb_tables_with_truncation(structure, basis, None)
    }

    fn from_gxtb_tables_with_truncation(
        structure: &Structure,
        basis: &BasisSet,
        radii: Option<gxtb::GammaExchangeTruncation>,
    ) -> Result<Self> {
        let mut onecenter_shell_tensor =
            gxtb_fock_onecenter_exchange_tensor_from_tables(structure, basis)?;
        onecenter_shell_tensor.mapv_inplace(|value| GXTB_MFX_FOCK_EXCHANGE_FRACTION * value);
        let mut runtime = Self::from_onecenter_shell_tensor(onecenter_shell_tensor)?
            .with_parameter_table(gxtb_kfock_parameter_table_with_truncation(structure, basis, radii)?);
        runtime.gamma_exchange_truncation = radii;
        runtime.local_correction_scales = Some(GxtbKfockLocalCorrectionScales::from_gxtb_tables(
            structure, basis,
        )?);
        Ok(runtime)
    }

    /// Build a replay runtime whose one-center source follows live SCC shell charges.
    ///
    /// The initial tensor is the fixed Eq.155 table projection so shape
    /// validation works before the first SCC call. Every dense-Fock call that
    /// supplies charge-channel shell charges refreshes it with the recovered
    /// Eq.155/159 source producer.
    pub fn from_gxtb_tables_with_live_shell_charges(
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Self> {
        Self::from_gxtb_tables_with_live_shell_charges_and_truncation(structure, basis, None)
    }

    pub(crate) fn from_gxtb_tables_with_live_shell_charges_and_truncation(
        structure: &Structure,
        basis: &BasisSet,
        radii: Option<gxtb::GammaExchangeTruncation>,
    ) -> Result<Self> {
        let mut runtime = Self::from_gxtb_tables_with_truncation(structure, basis, radii)?;
        runtime.onecenter_shell_tensor_source = GxtbKfockOnecenterSource::LiveShellCharges;
        Ok(runtime)
    }

    /// Build a replay runtime whose one-center source is regenerated from SI Eq.156.
    ///
    /// The table tensor is kept only as a shape/default placeholder.  During
    /// each density-channel replay, the runtime constructs `P_tilde = 0.5(PS+SP)`,
    /// projects it to the all-shell target/source `get_gons` window, and then
    /// applies the Eq.155/159 charge scaling.
    pub fn from_gxtb_tables_with_dual_density_charge_source(
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Self> {
        let mut runtime = Self::from_gxtb_tables(structure, basis)?;
        runtime.onecenter_shell_tensor_source = GxtbKfockOnecenterSource::DualDensityChargeWindow;
        Ok(runtime)
    }

    /// Build the default replay source when charge-channel shell charges exist.
    ///
    /// This follows the named released `get_onsite_kmatrix_ -> get_gons_`
    /// boundary, including its cache-1a0 charge-scaled one-center source.
    /// Paper-level SI Eq.155/159 construction remains separately named in
    /// `gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges`.
    pub fn from_gxtb_tables_and_shell_charges(
        structure: &Structure,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Self> {
        let mut runtime = Self::from_gxtb_tables(structure, basis)?;
        runtime.onecenter_shell_tensor_source = GxtbKfockOnecenterSource::LiveShellCharges;
        runtime.install_live_shell_charge_source(structure, basis, shell_charges)?;
        Ok(runtime)
    }

    pub fn onecenter_shell_tensor(&self) -> ArrayView3<'_, Real> {
        self.onecenter_shell_tensor.view()
    }

    pub(crate) fn begin_overlap_run(&mut self) {
        self.prepared_overlap_products = None;
        self.reuse_overlap_products = true;
    }

    pub(crate) fn retain_exact_blocks_for_density(
        &mut self,
        density: ArrayView2<'_, Real>,
        overlap: ArrayView2<'_, Real>,
    ) -> Result<Arc<GxtbExactAoBlocks>> {
        let blocks = self.exact_response_blocks(density, overlap)?;
        self.exact_ao_support = Some(Arc::clone(&blocks));
        Ok(blocks)
    }

    pub(crate) fn exact_blocks_for_density(
        &mut self,
        density: ArrayView2<'_, Real>,
        overlap: ArrayView2<'_, Real>,
    ) -> Result<Arc<GxtbExactAoBlocks>> {
        let blocks = self.retain_exact_blocks_for_density(density, overlap)?;
        if self.reuse_overlap_products && self.prepared_overlap_products.as_ref()
            .is_none_or(|(cached, _)| !Arc::ptr_eq(cached, &blocks))
        {
            self.prepared_overlap_products = Some((Arc::clone(&blocks),
                Arc::new(GxtbPreparedOverlap::new(&blocks, overlap))));
        }
        Ok(blocks)
    }

    /// Reuse the reference partition and include any additional tangent support.
    pub(crate) fn exact_response_blocks(
        &self,
        density: ArrayView2<'_, Real>,
        overlap: ArrayView2<'_, Real>,
    ) -> Result<Arc<GxtbExactAoBlocks>> {
        Ok(match self.exact_ao_support.as_ref() {
            // A connected support graph cannot grow any further. Retain the
            // same allocation across every later energy/Fock/gradient owner.
            Some(existing) if existing.blocks.len() <= 1 => Arc::clone(existing),
            Some(existing) => existing.merged_with_joint_support(density, overlap)?
                .map_or_else(|| Arc::clone(existing), Arc::new),
            None => Arc::new(GxtbExactAoBlocks::from_joint_support(density, overlap)?),
        })
    }

    pub(crate) fn response_weights(
        &self,
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<KfockResponseWeights> {
        let ones = Array2::ones((basis.nao, basis.nao));
        let zeros = Array2::zeros(ones.dim());
        let blocks = GxtbExactAoBlocks::from_joint_support(ones.view(), ones.view())?;
        let table = self.parameter_table.as_ref().expect("prepared exchange table");
        let fields = self.live_cache_fields.as_ref().expect("prepared exchange fields");
        let local = self.local_correction_scales.as_ref().expect("prepared exchange damping");
        let rotational = self.live_rotational_shell_scales.as_ref().expect("prepared exchange scales");
        let source = |sp, ps| {
            gxtb_kfock_overlap_density_source_from_prepared_fields_in_blocks(
                basis, sp, ps, table, local, fields, rotational.view(), structure.periodic, &blocks,
                &self.matrix_pool,
            )
        };
        Ok(KfockResponseWeights {
            overlap_density: source(ones.view(), zeros.view())?,
            density_overlap: source(zeros.view(), ones.view())?,
            invariant: gxtb_kfock_invariant_product_source_from_prepared_fields_in_blocks(
                basis, ones.view(), table, fields, rotational.view(), &blocks,
            )?,
        })
    }

    /// Semantic source policy used by the one-center exchange tensor.
    pub const fn onecenter_source(&self) -> GxtbKfockOnecenterSource {
        self.onecenter_shell_tensor_source
    }

    pub(crate) fn refresh_live_shell_charge_source_from_input(
        &mut self,
        input: DenseFockInput<'_>,
        require_shell_charges: bool,
    ) -> Result<()> {
        if self.onecenter_shell_tensor_source != GxtbKfockOnecenterSource::LiveShellCharges {
            return Ok(());
        }
        let Some(shell_charges) = input.charge_shell_charges else {
            if require_shell_charges {
                return Err(Error::InvalidInput(
                    "g-xTB SI Eq.155/159 live get_kfock source needs charge-channel shell charges"
                        .to_string(),
                ));
            }
            return Ok(());
        };
        let same_basis = self.live_charge_law.as_ref()
            .is_some_and(|law| law.matches(input.structure, input.basis));
        let already_current = same_basis && self.live_shell_charges.as_ref().is_some_and(|cached| {
            cached.len() == shell_charges.len()
                && cached
                    .iter()
                    .zip(shell_charges.iter())
                    .all(|(left, right)| left == right)
        }) && self.live_cache_fields.is_some()
            && self.live_rotational_shell_scales.is_some();
        if already_current {
            return Ok(());
        }
        self.install_live_shell_charge_source(input.structure, input.basis, shell_charges)
    }

    fn install_live_shell_charge_source(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<()> {
        if let (Some(law), Some(fields), Some(rotational), Some(previous)) = (
            self.live_charge_law.as_ref().filter(|law| law.matches(structure, basis)),
            self.live_cache_fields.as_mut(), self.live_rotational_shell_scales.as_mut(),
            self.live_shell_charges.as_mut(),
        ) {
            validate_gxtb_fock_atom_shell_basis(basis, "onsite charge update")?;
            if shell_charges.len() != basis.nsh || shell_charges.iter().any(|q| !q.is_finite()) {
                return Err(Error::InvalidInput("invalid g-xTB exchange shell charges".into()));
            }
            // Eq. 155/159 has a constant charge derivative for this basis.
            // Evaluate from the neutral tensor to avoid drift across restarts.
            for (atom, &count) in basis.nsh_at.iter().enumerate() {
                let first = basis.ish_at[atom];
                for t in 0..count {
                    let qt = law.charge_scale[[t, atom]] * shell_charges[first + t];
                    for s in 0..count {
                        let qs = law.charge_scale[[s, atom]] * shell_charges[first + s];
                        let value = law.neutral_lambda[[t, s, atom]] * (1.0 - 0.5 * (qt + qs));
                        if !value.is_finite() {
                            self.onecenter_shell_tensor.assign(&fields.charge_scaled_lambda);
                            return Err(Error::Numerical("nonfinite onsite exchange coefficient".into()));
                        }
                        self.onecenter_shell_tensor[[t, s, atom]] = value;
                    }
                }
            }
            fields.charge_scaled_lambda.assign(&self.onecenter_shell_tensor);
            for (atom, &count) in basis.nsh_at.iter().enumerate() {
                let first = basis.ish_at[atom];
                for t in 0..count {
                    let n = basis.nao_sh[first + t];
                    let value = if n == 1 { 0.0 } else {
                        fields.charge_scaled_lambda[[t, t, atom]] / (2 * n) as Real
                    };
                    fields.rotational_same_shell_scale[[t, atom]] = value;
                    rotational[first + t] = value;
                }
            }
            previous.assign(&shell_charges);
            return Ok(());
        }
        let mut neutral_lambda = gxtb_fock_onecenter_exchange_tensor_from_tables(structure, basis)?;
        let charge_scale = gxtb_fock_charge_exchange_scaling_by_atom_shell(basis)?;
        let fields = onsite_cache_from_parameters(
            basis, shell_charges, GXTB_MFX_FOCK_EXCHANGE_FRACTION, &neutral_lambda, &charge_scale,
        )?;
        let rotational_shell_scales =
            gxtb_onsite_rotational_shell_scales(basis, fields.rotational_same_shell_scale.view())?;
        neutral_lambda *= GXTB_MFX_FOCK_EXCHANGE_FRACTION;
        self.live_charge_law = Some(Arc::new(OnsiteChargeLaw {
            elements: structure.elements.clone(), shell_counts: basis.nsh_at.clone(),
            shell_starts: basis.ish_at.clone(), ao_counts: basis.nao_sh.clone(),
            neutral_lambda, charge_scale,
        }));
        self.onecenter_shell_tensor = fields.charge_scaled_lambda.clone();
        self.live_shell_charges = Some(shell_charges.to_owned());
        self.live_cache_fields = Some(fields);
        self.live_rotational_shell_scales = Some(rotational_shell_scales);
        Ok(())
    }

    /// Attach explicit shell-pair coefficients for the dense product source.
    ///
    /// Without this table the runtime constructs the all-element SI Eq. 153
    /// `gamma^MFX o P` table from released element/shell parameters. Supplying
    /// coefficients is reserved for explicit binary-oracle diagnostics and
    /// derivative paths that already own the corresponding table variation.
    pub fn with_parameter_table(mut self, parameter_table: GxtbParameterTable) -> Self {
        self.parameter_table = Some(parameter_table);
        self
    }

    /// Replace BO/onsite/RI scale slots for an explicit fixed-density audit.
    /// The normal constructor and runtime are unchanged.
    #[cfg(feature = "gxtb-audit")]
    pub fn with_local_correction_scales_for_audit(
        mut self,
        scales: GxtbKfockLocalCorrectionScales,
    ) -> Self {
        // Audit callers modify only values of validated table-derived arrays;
        // the existing runtime validates all dimensions before contraction.
        self.local_correction_scales = Some(scales);
        self
    }

    pub fn from_onecenter_shell_tensor_and_parameter_table(
        onecenter_shell_tensor: Array3<Real>,
        parameter_table: GxtbParameterTable,
    ) -> Result<Self> {
        Ok(Self::from_onecenter_shell_tensor(onecenter_shell_tensor)?
            .with_parameter_table(parameter_table))
    }

    pub fn parameter_table(&self) -> Option<&GxtbParameterTable> {
        self.parameter_table.as_ref()
    }

    #[cfg(feature = "webgpu")]
    pub(crate) fn prepare_resident_webgpu_metadata_f32(
        &self,
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<GxtbKfockDirectPreparedF32> {
        if !matches!(
            structure.periodic,
            PeriodicBoundary::None | PeriodicBoundary::Bulk
        ) || self.onecenter_shell_tensor_source != GxtbKfockOnecenterSource::LiveShellCharges
        {
            return Err(Error::InvalidInput("resident KFOCK requires the released live shell-charge owner and finite or bulk geometry".into()));
        }
        let n = basis.nao;
        let nsh = basis.nsh;
        let nat = structure.natoms;
        if n == 0
            || nsh == 0
            || n > u32::MAX as usize
            || nsh > u32::MAX as usize
            || nat > u32::MAX as usize
        {
            return Err(Error::InvalidInput(
                "resident KFOCK dimensions exceed the device index range".into(),
            ));
        }
        let parameter_table = self.parameter_table.as_ref().ok_or_else(|| {
            Error::InvalidInput("resident KFOCK requires the shell parameter table".into())
        })?;
        let scales = self.local_correction_scales.as_ref().ok_or_else(|| {
            Error::InvalidInput("resident KFOCK requires the cluster-1 scale fields".into())
        })?;
        let lambda0 = gxtb_fock_onecenter_exchange_tensor_from_tables(structure, basis)?;
        let kq = gxtb_fock_charge_exchange_scaling_by_atom_shell(basis)?;
        let max_local = lambda0.dim().0;
        if parameter_table.density.dim() != (nsh, nsh)
            || scales.atom_bond_order_damping_matrix.dim() != (nat, nat)
            || kq.dim() != (max_local, nat)
        {
            return Err(Error::InvalidInput(
                "resident KFOCK metadata shapes are inconsistent".into(),
            ));
        }
        let shell_square = nsh.checked_mul(nsh).ok_or_else(|| {
            Error::InvalidInput("resident KFOCK shell-square overflows usize".into())
        })?;
        let derivative_len = max_local
            .checked_mul(max_local)
            .and_then(|v| v.checked_mul(nsh))
            .ok_or_else(|| {
                Error::InvalidInput("resident KFOCK derivative extent overflows usize".into())
            })?;
        let rotational_len = max_local.checked_mul(nsh).ok_or_else(|| {
            Error::InvalidInput("resident KFOCK rotational extent overflows usize".into())
        })?;
        let mut output = GxtbKfockDirectPreparedF32 {
            resident_pair_base_sp: vec![[0.0; 2]; shell_square],
            resident_pair_prefactor: vec![0.0; shell_square],
            resident_ao_shell: vec![0; n],
            resident_ao_coefficients: vec![[0.0; 2]; n],
            shell_owner_local: Vec::with_capacity(nsh),
            shell_ao_range: Vec::with_capacity(nsh),
            charge_derivative: vec![0.0; derivative_len],
            rotational_derivative: vec![0.0; rotational_len],
            atom_count: nat,
            max_local_shells: max_local,
            n,
            ..Default::default()
        };
        for target in 0..nsh {
            let atom = basis.sh2at[target];
            let local_target = target - basis.ish_at[atom];
            let angular = gxtb_get_gons_shell_angular_momentum(basis, target)?;
            let start = basis.iao_sh[target];
            let count = basis.nao_sh[target];
            let end = start.checked_add(count).ok_or_else(|| {
                Error::InvalidInput("resident KFOCK AO range overflows usize".into())
            })?;
            if end > n || count == 0 {
                return Err(Error::InvalidInput(
                    "resident KFOCK AO range is inconsistent".into(),
                ));
            }
            output
                .shell_owner_local
                .push([atom as u32, local_target as u32]);
            output.shell_ao_range.push([start as u32, count as u32]);
            let target_scale = kq[[local_target, atom]];
            let normalization = if angular == 0 {
                0.0
            } else {
                1.0 / (4 * angular + 2) as f32
            };
            output.resident_ao_shell[start..end].fill(target as u32);
            output.resident_ao_coefficients[start..end].fill([target_scale as f32, normalization]);
            for source in 0..nsh {
                let source_atom = basis.sh2at[source];
                let local_source = source - basis.ish_at[source_atom];
                // Prepared tables carry the actual finite or periodic kernel.
                // Preserve the same coefficients in CPU and resident Fock builds.
                let base = parameter_table.density[[target, source]];
                let base_sp = base - 4.0 * scales.atom_bond_order_damping_matrix[[atom, source_atom]];
                let prefactor = if atom == source_atom {
                    GXTB_MFX_FOCK_EXCHANGE_FRACTION * lambda0[[local_target, local_source, atom]]
                } else {
                    0.0
                };
                output.resident_pair_base_sp[target * nsh + source] = [base as f32, base_sp as f32];
                output.resident_pair_prefactor[target * nsh + source] = prefactor as f32;
                if atom == source_atom {
                    // Released get_gons cache+0x218: preserve both f64 increments
                    // before narrowing the coincident target/source derivative.
                    let derivative = -0.5 * prefactor;
                    let lhs = derivative * target_scale;
                    let rhs = derivative * kq[[local_source, atom]];
                    let offset = (local_target * max_local + local_source) * nsh;
                    if target == source {
                        output.charge_derivative[offset + target] = (lhs + rhs) as f32;
                    } else {
                        output.charge_derivative[offset + target] = lhs as f32;
                        output.charge_derivative[offset + source] = rhs as f32;
                    }
                }
            }
            // Released get_gons cache+0x2f0, including its zero s-shell branch.
            if angular != 0 {
                output.rotational_derivative[local_target * nsh + target] =
                    (-GXTB_MFX_FOCK_EXCHANGE_FRACTION
                        * target_scale
                        * lambda0[[local_target, local_target, atom]]
                        / (4 * angular + 2) as f64) as f32;
            }
        }
        Ok(output)
    }

    pub(crate) fn validate_input(
        &self,
        input: DenseFockInput<'_>,
        fock_len: Option<usize>,
    ) -> Result<()> {
        let nao = input.basis.nao();
        if nao == 0 {
            return Err(Error::InvalidInput(
                "g-xTB recovered get_kfock dense Fock needs at least one AO".to_string(),
            ));
        }
        if input.structure.natoms != input.basis.nsh_at.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock structure/basis atom count mismatch: {} atoms, {} basis atom shell counts",
                input.structure.natoms,
                input.basis.nsh_at.len()
            )));
        }
        if input.overlap.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock overlap shape {:?} does not match AO shape ({nao}, {nao})",
                input.overlap.dim()
            )));
        }
        if input.nspin > input.density.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock input requests {} spin channels but only {} density matrices are available",
                input.nspin,
                input.density.len()
            )));
        }
        if let Some(fock_len) = fock_len {
            if input.nspin > fock_len {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock input requests {} spin channels but only {fock_len} Fock matrices are available",
                    input.nspin
                )));
            }
        }
        for spin in 0..input.nspin {
            if input.density[spin].dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock density channel {spin} shape {:?} does not match AO shape ({nao}, {nao})",
                    input.density[spin].dim()
                )));
            }
        }

        let max_shells = input.basis.nsh_at.iter().copied().max().unwrap_or(0);
        let expected_tensor_shape = (max_shells, max_shells, input.structure.natoms);
        if self.onecenter_shell_tensor.dim() != expected_tensor_shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock one-center tensor shape {:?} does not match expected {:?}",
                self.onecenter_shell_tensor.dim(),
                expected_tensor_shape
            )));
        }
        if let Some(parameter_table) = &self.parameter_table {
            let expected_parameter_shape = (input.basis.nsh, input.basis.nsh);
            if parameter_table.dim() != expected_parameter_shape {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock product-source coefficient shape {:?} does not match expected {:?}",
                    parameter_table.dim(),
                    expected_parameter_shape
                )));
            }
        }

        Ok(())
    }

    /// Replay one restricted spin channel of the recovered shared dense `get_kfock` path.
    ///
    /// This compatibility wrapper uses the released one-channel normalization.
    pub fn evaluate_density(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
    ) -> Result<GxtbKfockDensityEvaluation> {
        self.evaluate_density_with_nspin(structure, basis, overlap, density, 1)
    }

    /// Replay one spin channel with the released restricted/unrestricted normalization.
    pub fn evaluate_density_with_nspin(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
    ) -> Result<GxtbKfockDensityEvaluation> {
        let spin_scale = gxtb_get_kfock_spin_scale(nspin)?;
        let nao = basis.nao();
        let source_families = gxtb_kfock_hadamard_sources_from_density_overlap(density, overlap)?;
        let local_correction_scales = if let Some(fields) = self.local_correction_scales.as_ref() {
            fields.clone()
        } else {
            GxtbKfockLocalCorrectionScales::from_gxtb_tables(structure, basis)?
        };
        let onsite_ri_bo_sources = GxtbKfockLocalCorrectionSources {
            source_families,
            local_correction_scales,
        };
        let dynamic_onecenter_shell_tensor = if self.onecenter_shell_tensor_source
            == GxtbKfockOnecenterSource::DualDensityChargeWindow
        {
            Some(gxtb_kfock_charge_scaled_onecenter_tensor_from_dual_density(
                structure, basis, overlap, density,
            )?)
        } else {
            None
        };
        let live_cache_fields = if let Some(fields) = self.live_cache_fields.as_ref() {
            Some(fields.clone())
        } else {
            self.live_shell_charges
                .as_ref()
                .map(|shell_charges| {
                    gxtb_onsite_exchange_cache_from_shell_charges(
                        structure,
                        basis,
                        shell_charges.view(),
                    )
                })
                .transpose()?
        };
        let live_rotational_shell_scales =
            if let Some(scales) = self.live_rotational_shell_scales.as_ref() {
                Some(scales.clone())
            } else {
                live_cache_fields
                    .as_ref()
                    .map(|fields| {
                        gxtb_onsite_rotational_shell_scales(
                            basis,
                            fields.rotational_same_shell_scale.view(),
                        )
                    })
                    .transpose()?
            };
        let onecenter_shell_tensor = live_cache_fields
            .as_ref()
            .map(|fields| &fields.charge_scaled_lambda)
            .or(dynamic_onecenter_shell_tensor.as_ref())
            .map(|tensor| tensor.view())
            .unwrap_or_else(|| self.onecenter_shell_tensor.view());
        let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
            density,
            overlap,
            Array2::<Real>::zeros((nao, nao)).view(),
            1,
            basis,
            onecenter_shell_tensor,
        )?;
        let parameter_table = if let Some(parameter_table) = &self.parameter_table {
            parameter_table.clone()
        } else {
            gxtb_kfock_default_parameter_table(structure, basis)?
        };
        let source_producer_source_family = gxtb_kfock_product_sources(basis, density, overlap)?;
        let dense_exchange_product_source = if let (Some(onsite_cache), Some(rotational_scales)) = (
            live_cache_fields.as_ref(),
            live_rotational_shell_scales.as_ref(),
        ) {
            gxtb_kfock_invariant_product_source_from_prepared_fields(
                basis,
                density,
                &parameter_table,
                onsite_cache,
                rotational_scales.view(),
            )?
        } else {
            gxtb_kfock_product_source_from_parameter_table(
                basis,
                &source_producer_source_family,
                &parameter_table,
            )?
        };
        let mut overlap_density_hadamard_source = Array2::<Real>::zeros((nao, nao));
        let mut sandwiched_density_hadamard_source = Array2::<Real>::zeros((nao, nao));
        let mut density_hadamard_source = Array2::<Real>::zeros((nao, nao));
        let mut source_accumulator_before_final_overlap = Array2::<Real>::zeros((nao, nao));
        let loop_entry = if let (Some(onsite_cache), Some(rotational_scales)) = (
            live_cache_fields.as_ref(),
            live_rotational_shell_scales.as_ref(),
        ) {
            let overlap_density_terms = gxtb_kfock_overlap_density_source_from_prepared_fields(
                basis,
                onsite_ri_bo_sources
                    .source_families
                    .overlap_density_source
                    .view(),
                source_stage.density_overlap_workspace.view(),
                &parameter_table,
                &onsite_ri_bo_sources.local_correction_scales,
                onsite_cache,
                rotational_scales.view(),
                structure.periodic,
            )?;
            let sandwiched_density_source = onsite_ri_bo_sources
                .source_families
                .half_overlap_density_overlap_source
                .view();
            let sandwiched_density_terms = if matches!(structure.periodic, PeriodicBoundary::None | PeriodicBoundary::Bulk) {
                gxtb_kfock_invariant_product_source_from_prepared_fields(
                    basis,
                    sandwiched_density_source,
                    &parameter_table,
                    onsite_cache,
                    rotational_scales.view(),
                )?
            } else {
                gxtb_kfock_local_product_source_from_prepared_fields(
                    basis,
                    sandwiched_density_source,
                    onsite_cache,
                    rotational_scales.view(),
                )?
            };
            overlap_density_hadamard_source.assign(&overlap_density_terms);
            sandwiched_density_hadamard_source.assign(&sandwiched_density_terms);
            let density_terms = if matches!(structure.periodic, PeriodicBoundary::None | PeriodicBoundary::Bulk) {
                dense_exchange_product_source.clone()
            } else {
                gxtb_kfock_local_product_source_from_prepared_fields(
                    basis,
                    density,
                    onsite_cache,
                    rotational_scales.view(),
                )?
            };
            density_hadamard_source.assign(&density_terms);

            // x86 before/after captures at the DSYMM and DGEMM callsites prove
            // beta=1 accumulation at both outputs. Preserve the already-built
            // cluster-1 workspace and cluster-2 cache rather than overwriting
            // zero scratch matrices as the earlier replay did.
            let mut source_accumulator = overlap_density_terms;
            gxtb_kfock_add_symmetric_onsite_source(
                &mut source_accumulator,
                overlap,
                source_stage
                    .onsite_fx_vectors
                    .onsite_fx_density_column
                    .view(),
            )?;
            source_accumulator += &(overlap.dot(&density_terms) * 0.5);
            source_accumulator_before_final_overlap.assign(&source_accumulator);
            // The cluster-2 local cache remains in cache+0x3b0 while the
            // cluster-3 DSYMM/DGEMM product is assembled in its late scratch.
            // The final AO-cache handoff adds that product to the retained
            // cluster-2 cache.  In the frozen periodic NaCl capture, omitting
            // sandwiched_density_terms predicts every final off-diagonal residual exactly.
            sandwiched_density_terms + source_accumulator.dot(&overlap)
        } else {
            gxtb_kfock_dense_loop_entry_stage_product_sym(
                overlap,
                &source_stage,
                dense_exchange_product_source.view(),
                Array2::<Real>::zeros((nao, nao)).view(),
            )?
        };
        let scatter_indices = gxtb_kfock_default_ao_cache_scatter_indices(nao)?;
        let mutation = gxtb_kfock_assemble_cache_from_source_stage_sym(
            loop_entry.view(),
            overlap,
            &source_stage,
            &scatter_indices,
            spin_scale,
        )?;
        Ok(GxtbKfockDensityEvaluation {
            onsite_ri_bo_sources,
            parameter_table,
            live_cache_fields,
            live_rotational_shell_scales,
            source_producer_source_family,
            source_stage,
            dense_exchange_product_source,
            overlap_density_hadamard_source,
            sandwiched_density_hadamard_source,
            density_hadamard_source,
            source_accumulator_before_final_overlap,
            dense_exchange_loop_entry: loop_entry,
            cache_assembly: mutation,
        })
    }

    /// Evaluate only the AO cache consumed by the normal finite SCF runtime.
    ///
    /// The full replay above intentionally retains every captured diagnostic
    /// plane and independently rebuilds the same `P*S`, `S*P`, and
    /// `0.5*S*P*S` products for several consumers. This compact path forms
    /// those three canonical products once, feeds the captured live-cache
    /// cluster topology, and returns only the final post-density_terms cache.
    pub(crate) fn production_cache_for_density_with_nspin(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
    ) -> Result<Array2<Real>> {
        self.production_cache_for_density_with_nspin_and_exact_blocks(
            structure, basis, overlap, density, nspin, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn production_cache_for_density_with_nspin_and_exact_blocks(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
        exact_blocks: Option<&GxtbExactAoBlocks>,
    ) -> Result<Array2<Real>> {
        Ok(self
            .production_cache_and_scalar_response_with_nspin_and_exact_blocks(
                structure,
                basis,
                overlap,
                density,
                nspin,
                exact_blocks,
            )?
            .0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn production_cache_and_scalar_response_with_nspin_and_exact_blocks(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
        exact_blocks: Option<&GxtbExactAoBlocks>,
    ) -> Result<(Array2<Real>, Array1<Real>)> {
        self.production_cache_with_reference(structure, basis, overlap, density, nspin, exact_blocks, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn production_cache_with_reference(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
        exact_blocks: Option<&GxtbExactAoBlocks>,
        response: Option<KfockResponseSources<'_>>,
    ) -> Result<(Array2<Real>, Array1<Real>)> {
        self.production_cache_retaining(
            structure, basis, overlap, density, nspin, exact_blocks, response, false,
        )
        .map(|(cache, scalar, _)| (cache, scalar))
    }

    /// The production cache of a molecular density together with the products
    /// its nuclear gradient consumes (`None` outside the finite symmetric path).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn production_cache_with_gradient_products(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
        exact_blocks: &GxtbExactAoBlocks,
    ) -> Result<(Array2<Real>, Array1<Real>, Option<KfockGradientProducts>)> {
        self.production_cache_retaining(
            structure, basis, overlap, density, nspin, Some(exact_blocks), None, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn production_cache_retaining(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
        exact_blocks: Option<&GxtbExactAoBlocks>,
        response: Option<KfockResponseSources<'_>>,
        retain: bool,
    ) -> Result<(Array2<Real>, Array1<Real>, Option<KfockGradientProducts>)> {
        // Bulk uses the full MFX contractions below, which do not require translation symmetry.
        // Other periodic geometries use the full replay.
        let canonical_bulk = structure.periodic == PeriodicBoundary::Bulk && exact_blocks.is_some();
        if (structure.periodic != PeriodicBoundary::None
            && !self.periodic_translation_blocks_active
            && !canonical_bulk)
            || self.live_cache_fields.is_none()
            || self.live_rotational_shell_scales.is_none()
            || self.parameter_table.is_none()
            || self.local_correction_scales.is_none()
        {
            if response.is_some() {
                return Err(Error::InvalidInput("exchange tangent requires a prepared symmetric density".into()));
            }
            let cache =
                self.fock_matrix_for_density_with_nspin(structure, basis, overlap, density, nspin)?;
            let scalar_response = if let Some(fields) = self.live_cache_fields.as_ref() {
                gxtb_kfock_shell_charge_response_with_blocks(
                    basis,
                    density,
                    overlap,
                    fields,
                    gxtb_get_kfock_spin_scale(nspin)?,
                    exact_blocks,
                )?
            } else {
                Array1::zeros(basis.nsh)
            };
            return Ok((cache, scalar_response, None));
        }
        let owned_blocks;
        let blocks = match exact_blocks {
            Some(blocks) => blocks,
            None => {
                owned_blocks = GxtbExactAoBlocks::from_joint_support(density, overlap)?;
                &owned_blocks
            }
        };
        let support = response.as_ref().and_then(|response| response.overlap_support);
        #[cfg(feature = "runtime-diagnostics")]
        let compare = response.is_none() && structure.periodic != PeriodicBoundary::None
            && diagnostic_env_var_os!("TB_DEBUG_GXTB_PBC_COMPACT_COMPARE").is_some();
        let sources = self.prepare_cache_sources_retaining(
            structure, basis, overlap, density, nspin, blocks, response, retain,
        )?;
        let (cache, scalar, products) = self.lower_cache_sources_retaining(
            basis, overlap, density, nspin, blocks, support, sources, None,
        )?;
        #[cfg(feature = "runtime-diagnostics")]
        if compare {
            self.compare_compact_cache(structure, basis, overlap, density, nspin, blocks, &cache, &scalar)?;
        }
        Ok((cache, scalar, products))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_cache_sources(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
        blocks: &GxtbExactAoBlocks,
        response: Option<KfockResponseSources<'_>>,
    ) -> Result<KfockCacheSources> {
        self.prepare_cache_sources_retaining(
            structure, basis, overlap, density, nspin, blocks, response, false,
        )
    }

    /// With `retain`, a molecular symmetric density keeps `P*S` and
    /// `0.5*S*P*S` for its gradient: the invariant and cluster-2 sources are
    /// written to fresh arrays instead of over those products, with the same
    /// values, and the cluster-1 column DAXPY moves into the lowering pass.
    #[allow(clippy::too_many_arguments)]
    fn prepare_cache_sources_retaining(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
        blocks: &GxtbExactAoBlocks,
        mut response: Option<KfockResponseSources<'_>>,
        retain: bool,
    ) -> Result<KfockCacheSources> {
        let collect_timing = diagnostic_env_var_os!("TB_DEBUG_GXTB_KFOCK_TIMING").is_some();
        let total_started = crate::time::Instant::now();
        validate_ofx_matrix_inputs(
            basis,
            "compact finite g-xTB get_kfock cache",
            density,
            overlap,
        )?;
        let parameter_table = self.parameter_table.as_ref().expect("checked above");
        let live_cache_fields = self.live_cache_fields.as_ref().expect("checked above");
        let rotational_shell_scales = self
            .live_rotational_shell_scales
            .as_ref()
            .expect("checked above");
        let local_correction_scales = self
            .local_correction_scales
            .as_ref()
            .expect("checked above");

        // x64 line 1468: P*S.  SCF and response densities and the overlap are
        // symmetric to roundoff, so S*P = (P*S)^T and S*P*S is computed as a
        // lower triangle and reflected.
        let products_started = crate::time::Instant::now();
        debug_assert!(
            matches!(blocks.can_reuse_symmetric_reverse_product(density, overlap), Ok(true)),
            "g-xTB exchange requires symmetric density and overlap"
        );
        let support = response.as_ref().and_then(|r| r.overlap_support);
        let retain = retain && response.is_none() && structure.periodic == PeriodicBoundary::None;
        let overlap_products = support.is_none().then(|| {
            if response.is_none() {
                if let Some((cached_blocks, products)) = &self.prepared_overlap_products {
                    if std::ptr::eq(cached_blocks.as_ref(), blocks) {
                        return Arc::clone(products);
                    }
                }
            }
            Arc::new(GxtbPreparedOverlap::new(blocks, overlap))
        });
        let (prepared_ps, prepared_half) = response.as_mut()
            .and_then(|r| r.tangent_products.take()).unzip();
        let density_overlap = if let Some(ps) = prepared_ps {
            ps
        } else if let Some(support) = support {
            support.right_product(density, overlap)?
        } else {
            overlap_products.as_ref().expect("prepared overlap").right_product(blocks, density, overlap, &self.matrix_pool)?
        };
        let overlap_density = density_overlap.t();
        let mut half_overlap_density_overlap = if let Some(half) = prepared_half {
            half
        } else if let Some(support) = support {
            support.right_product(overlap_density, overlap)? * 0.5
        } else {
            overlap_products.as_ref().expect("prepared overlap").symmetric_right_product(blocks, overlap_density, overlap, 0.5, &self.matrix_pool)?
        };
        // Each diagonal entry of (PS)^T S is the dot product of matching
        // columns of PS and S. Exact blocks omit only zero terms.
        let product_row_sum_source = &half_overlap_density_overlap.diag() * 2.0;
        let products_elapsed = products_started.elapsed();
        let onsite_started = crate::time::Instant::now();
        let [mut onsite_fx_density_column, mut onsite_fx_density_overlap_diagonal, mut onsite_fx_product_row_sum] =
            onsite_shell_vectors(basis, live_cache_fields.charge_scaled_lambda.view(), [
                density.diag(), density_overlap.diag(), product_row_sum_source.view(),
            ])?;
        if let Some(response) = &response {
            let vectors = gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter_all_atoms(
                response.onsite, basis, response.lambda.view(),
            )?;
            onsite_fx_density_column += &vectors.onsite_fx_density_column;
            onsite_fx_density_overlap_diagonal += &vectors.onsite_fx_density_overlap_diagonal;
            onsite_fx_product_row_sum += &vectors.onsite_fx_product_row_sum;
        }
        let onsite_elapsed = onsite_started.elapsed();
        // The scalar handoff consumes the three canonical products but not the
        // later AO-cache lowering.  Evaluate it before the periodic branch
        // reuses the 0.5*S*P*S allocation as the final cache.
        let spin_scale = gxtb_get_kfock_spin_scale(nspin)?;
        let scalar_response = if let Some(response) = &response {
            super::handoff::kfock_shell_potential_tangent(
                basis, response.reference, Some(density), overlap_density.view(),
                half_overlap_density_overlap.view(), live_cache_fields, spin_scale,
            )?
        } else {
            gxtb_get_kfock_scalar_response_from_prepared_products(
                basis, density, overlap_density.view(), half_overlap_density_overlap.view(),
                live_cache_fields, spin_scale,
            )?
        };

        // Bulk carries the Gamma-only MFX coefficient and the captured zero BO
        // coefficient. Its MFX contractions still need the finite owner's full
        // matrix support; zero BO alone does not select the compact branch.
        let periodic_compact = !matches!(structure.periodic, PeriodicBoundary::None | PeriodicBoundary::Bulk);
        let overlap_density_term_started = crate::time::Instant::now();
        let mut overlap_density_terms = if let Some(response) = &response {
            response.weights.overlap_source(overlap_density, density_overlap.view())
        } else {
            gxtb_kfock_overlap_density_source_from_prepared_fields_in_blocks(
                basis,
                overlap_density.view(),
                density_overlap.view(),
                parameter_table,
                local_correction_scales,
                live_cache_fields,
                rotational_shell_scales.view(),
                structure.periodic,
                blocks,
                &self.matrix_pool,
            )?
        };
        if let Some(response) = &response {
            let sp = response.reference[1];
            response.add_onsite(&mut overlap_density_terms, basis, sp.t(), sp)?;
        }
        let overlap_density_term_elapsed = overlap_density_term_started.elapsed();
        // Scalar response and cluster 1 were the last consumers of PS/SP.
        // Reuse PS for the density-based source. No additional matrix copy occurs.
        let product_source_started = crate::time::Instant::now();
        let mut retained_density_overlap = None;
        let product_source = if periodic_compact {
            drop(density_overlap);
            None
        } else {
            let mut source = if retain {
                // Exact-block products are zero off the blocks, as is a zeroed array.
                let fresh = blocks.block_destination(&self.matrix_pool);
                retained_density_overlap = Some(density_overlap);
                fresh
            } else {
                density_overlap
            };
            if let Some(response) = &response {
                ndarray::Zip::from(&mut source)
                    .and(&response.weights.invariant)
                    .and(density)
                    .for_each(|target, &weight, &value| *target = weight * value);
                let p = response.reference[0];
                response.add_onsite(&mut source, basis, p, p)?;
            } else {
                gxtb_kfock_write_invariant_source_in_blocks(
                    &mut source,
                    basis,
                    parameter_table,
                    live_cache_fields,
                    rotational_shell_scales.view(),
                    blocks,
                    |mu, nu, _| density[[mu, nu]],
                )?;
            }
            Some(source)
        };
        let product_source_elapsed = product_source_started.elapsed();
        let sandwiched_density_term_started = crate::time::Instant::now();
        let mut retained_half = None;
        if periodic_compact {
            // The periodic cluster-2 source is atom-block diagonal. Its input
            // is no longer needed after the scalar handoff.
            gxtb_kfock_transform_to_local_product_source_in_place(
                &mut half_overlap_density_overlap,
                basis,
                live_cache_fields,
                rotational_shell_scales.view(),
            )?;
        } else if let Some(response) = &response {
            half_overlap_density_overlap *= &response.weights.invariant;
        } else {
            validate_ofx_matrix_inputs(
                basis,
                "g-xTB blocked invariant line-3220 product source",
                half_overlap_density_overlap.view(),
                half_overlap_density_overlap.view(),
            )?;
            if retain {
                let half = half_overlap_density_overlap;
                let mut cluster2 = blocks.block_destination(&self.matrix_pool);
                gxtb_kfock_write_invariant_source_in_blocks(
                    &mut cluster2,
                    basis,
                    parameter_table,
                    live_cache_fields,
                    rotational_shell_scales.view(),
                    blocks,
                    |mu, nu, _| half[[mu, nu]],
                )?;
                half_overlap_density_overlap = cluster2;
                retained_half = Some(half);
            } else {
                gxtb_kfock_write_invariant_source_in_blocks(
                    &mut half_overlap_density_overlap,
                    basis,
                    parameter_table,
                    live_cache_fields,
                    rotational_shell_scales.view(),
                    blocks,
                    |_, _, value| value,
                )?;
            }
        }
        if let Some(response) = &response {
            let half = response.reference[2];
            response.add_onsite(&mut half_overlap_density_overlap, basis, half, half)?;
        }
        let sandwiched_density_term_elapsed = sandwiched_density_term_started.elapsed();
        // Captured live-cache topology: cluster 1 is retained, line 3211
        // adds the onsite column source, cluster 3 adds 0.5*S*X, and the
        // final DGEMM accumulates that product into retained cluster 2.
        let lowering_started = crate::time::Instant::now();
        let mut source_accumulator = overlap_density_terms;
        let retained = match (retained_density_overlap, retained_half) {
            (Some(density_overlap), Some(half_overlap_density_overlap)) => Some(RetainedProducts {
                density_overlap,
                half_overlap_density_overlap,
                onsite_fx_density_overlap_diagonal: onsite_fx_density_overlap_diagonal.clone(),
                onsite_fx_density_column,
            }),
            _ => {
                if let Some(support) = support {
                    support.add_overlap_column_scale(
                        source_accumulator.view_mut(), overlap, onsite_fx_density_column.view(), 0.25,
                    );
                } else {
                    blocks.scaled_column_daxpy(
                        &mut source_accumulator, overlap, onsite_fx_density_column.view(), 0.25,
                    )?;
                }
                None
            }
        };
        Ok(KfockCacheSources {
            retained,
            overlap_products,
            accumulator: source_accumulator,
            invariant: product_source,
            sandwich: half_overlap_density_overlap,
            row_scale: onsite_fx_density_overlap_diagonal,
            diagonal: onsite_fx_product_row_sum,
            scalar: scalar_response,
            timing: collect_timing.then(|| KfockCacheTiming {
                started: total_started,
                lowering: lowering_started,
                products: products_elapsed.as_secs_f64() * 1.0e3,
                onsite: onsite_elapsed.as_secs_f64() * 1.0e3,
                invariant: product_source_elapsed.as_secs_f64() * 1.0e3,
                cluster1: overlap_density_term_elapsed.as_secs_f64() * 1.0e3,
                cluster2: sandwiched_density_term_elapsed.as_secs_f64() * 1.0e3,
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_cache_sources(
        &self,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
        blocks: &GxtbExactAoBlocks,
        support: Option<&MetricProductSupport>,
        sources: KfockCacheSources,
        handoff: Option<ArrayView1<'_, Real>>,
    ) -> Result<(Array2<Real>, Array1<Real>)> {
        self.lower_cache_sources_retaining(
            basis, overlap, density, nspin, blocks, support, sources, handoff,
        )
        .map(|(cache, scalar, _)| (cache, scalar))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_cache_sources_retaining(
        &self,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
        blocks: &GxtbExactAoBlocks,
        support: Option<&MetricProductSupport>,
        mut sources: KfockCacheSources,
        handoff: Option<ArrayView1<'_, Real>>,
    ) -> Result<(Array2<Real>, Array1<Real>, Option<KfockGradientProducts>)> {
        let mut gradient_products = None;
        let mut right = None;
        if let Some(invariant) = sources.invariant.take() {
            if let Some(support) = support {
                support.add_left_product(&mut sources.accumulator, overlap, invariant.view(), 0.5)?;
                support.add_right_product(
                    &mut sources.sandwich, sources.accumulator.view(), overlap, 1.0,
                )?;
            } else if let Some(retained) = sources.retained.take() {
                let pool = &self.matrix_pool;
                let products = sources.overlap_products.as_ref().expect("prepared overlap");
                let mut first_product = products.left_product(blocks, overlap, invariant.view(), pool)?;
                pool.recycle(invariant);
                fuse_retained_accumulator(
                    blocks,
                    &mut sources.accumulator,
                    &mut first_product,
                    overlap,
                    retained.onsite_fx_density_column.view(),
                )?;
                right = Some(products.right_product(blocks, sources.accumulator.view(), overlap, pool)?);
                gradient_products = Some(KfockGradientProducts {
                    density_overlap: retained.density_overlap,
                    half_overlap_density_overlap: retained.half_overlap_density_overlap,
                    first_product,
                    onsite_fx_density_column: retained.onsite_fx_density_column,
                    onsite_fx_density_overlap_diagonal: retained.onsite_fx_density_overlap_diagonal,
                });
            } else {
                let products = sources.overlap_products.as_ref().expect("prepared overlap");
                let pool = &self.matrix_pool;
                let left = products.left_product(blocks, overlap, invariant.view(), pool)?;
                pool.recycle(invariant);
                blocks.par_add_scaled(&mut sources.accumulator, left.view(), 0.5)?;
                pool.recycle(left);
                right = Some(products.right_product(blocks, sources.accumulator.view(), overlap, pool)?);
            }
        } else {
            // B_local is exact atom-block support.  Evaluate S*B_local as
            // small right-side block products instead of materializing B and
            // issuing another full cubic GEMM.
            gxtb_kfock_accumulate_overlap_local_product_source(
                &mut sources.accumulator,
                overlap,
                basis,
                density,
                self.live_cache_fields.as_ref().expect("prepared onsite fields"),
                self.live_rotational_shell_scales.as_ref().expect("prepared rotational fields").view(),
                0.5,
            )?;
            blocks.add_scaled_product(
                &mut sources.sandwich, sources.accumulator.view(), overlap, 1.0,
            )?;
        }
        let (cache, scalar) = sources.finish_with_product(
            overlap, basis, nspin, blocks, support, handoff, &self.matrix_pool, right,
        )?;
        Ok((cache, scalar, gradient_products))
    }

    #[cfg(feature = "runtime-diagnostics")]
    #[allow(clippy::too_many_arguments)]
    fn compare_compact_cache(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
        blocks: &GxtbExactAoBlocks,
        final_cache: &Array2<Real>,
        scalar_response: &Array1<Real>,
    ) -> Result<()> {
        let reference =
            self.fock_matrix_for_density_with_nspin(structure, basis, overlap, density, nspin)?;
        let reference_scalar = gxtb_kfock_shell_charge_response_with_blocks(
            basis,
            density,
            overlap,
            self.live_cache_fields.as_ref().expect("prepared onsite fields"),
            gxtb_get_kfock_spin_scale(nspin)?,
            Some(blocks),
        )?;
        let cache_max_abs = final_cache
            .iter()
            .zip(reference.iter())
            .map(|(compact, full)| (compact - full).abs())
            .fold(0.0_f64, f64::max);
        let cache_fro_reference = reference
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let cache_fro_error = final_cache
            .iter()
            .zip(reference.iter())
            .map(|(compact, full)| {
                let delta = compact - full;
                delta * delta
            })
            .sum::<f64>()
            .sqrt();
        let scalar_max_abs = scalar_response
            .iter()
            .zip(reference_scalar.iter())
            .map(|(compact, full)| (compact - full).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "DBG_GXTB_PBC_COMPACT_COMPARE nao={} cache_max_abs={:.16e}                  cache_rel_fro={:.16e} scalar_max_abs={:.16e}",
            basis.nao,
            cache_max_abs,
            if cache_fro_reference > 0.0 {
                cache_fro_error / cache_fro_reference
            } else {
                cache_fro_error
            },
            scalar_max_abs,
        );
        Ok(())
    }

    /// Replay one restricted spin channel of the recovered finite dense `get_kfock` AO cache.
    pub fn fock_matrix_for_density(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        self.fock_matrix_for_density_with_nspin(structure, basis, overlap, density, 1)
    }

    /// Replay one spin channel with the released restricted/unrestricted normalization.
    pub fn fock_matrix_for_density_with_nspin(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
    ) -> Result<Array2<Real>> {
        Ok(self
            .evaluate_density_with_nspin(structure, basis, overlap, density, nspin)?
            .cache_assembly
            .final_cache)
    }
}

/// Execute the recovered finite g-xTB `get_kfock` AO-cache path from an
/// explicit one-center source tensor.
///
/// This is intentionally not the compact SI Eq. 153 MFX expression. It includes
/// the density-overlap source staging, decoded upstream product-source production,
/// the line-3220/3244 `S_sym * X * S` handoff, post-density_terms cache mutation,
/// and final symmetrization. The caller supplies the one-center source tensor
/// explicitly because the default table-derived tensor is not yet a proven
/// substitute for the binary object slot on all systems.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_ao_cache_from_onecenter_tensor(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
) -> Result<Array2<Real>> {
    let runtime =
        GxtbKfockDenseFock::from_onecenter_shell_tensor(onecenter_shell_tensor.to_owned())?;
    runtime.fock_matrix_for_density(structure, basis, overlap, density)
}

/// Replay the recovered dense `get_kfock` AO cache using the SI Eq.156 producer.
///
/// D4/revD4 is not part of this electronic cache replay.  The returned matrix is
/// the finite K-Fock AO cache generated by Eq.156 -> Eq.155/159 -> recovered
/// dense `get_kfock` staging for one density channel.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_ao_cache_from_eq156_dual_density_charge_source(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    let runtime =
        GxtbKfockDenseFock::from_gxtb_tables_with_dual_density_charge_source(structure, basis)?;
    runtime.fock_matrix_for_density(structure, basis, overlap, density)
}

/// Replay the recovered dense `get_kfock` AO cache for unrestricted α/β densities.
///
/// The one-center source tensor is built independently from the α and β
/// SI Eq.156 dual-density windows.  This is the open-shell counterpart of
/// [`gxtb_kfock_ao_cache_from_eq156_dual_density_charge_source`] and keeps the
/// same-spin exchange channels separated until the caller combines final Fock
/// blocks.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_spin_resolved_ao_cache_from_eq156_dual_density_charge_source(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    alpha_density: ArrayView2<'_, Real>,
    beta_density: ArrayView2<'_, Real>,
) -> Result<GxtbKfockSpinResolvedAoCache> {
    let parameter_table = gxtb_kfock_parameter_table_from_ao_gamma(
        basis,
        Array2::<Real>::ones(overlap.dim()).view(),
    )?;
    gxtb_kfock_spin_resolved_ao_cache_from_eq156_dual_density_charge_source_and_parameter_table(
        structure,
        basis,
        overlap,
        alpha_density,
        beta_density,
        parameter_table,
    )
}

/// Replay unrestricted α/β Eq.156 K-Fock with an explicit shell-pair parameter table.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_spin_resolved_ao_cache_from_eq156_dual_density_charge_source_and_parameter_table(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    alpha_density: ArrayView2<'_, Real>,
    beta_density: ArrayView2<'_, Real>,
    parameter_table: GxtbParameterTable,
) -> Result<GxtbKfockSpinResolvedAoCache> {
    if alpha_density.dim() != beta_density.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB unrestricted Eq.156 get_kfock alpha/beta density shapes differ: {:?} vs {:?}",
            alpha_density.dim(),
            beta_density.dim()
        )));
    }

    let alpha_onecenter = gxtb_kfock_charge_scaled_onecenter_tensor_from_dual_density(
        structure,
        basis,
        overlap,
        alpha_density,
    )?;
    let beta_onecenter = gxtb_kfock_charge_scaled_onecenter_tensor_from_dual_density(
        structure,
        basis,
        overlap,
        beta_density,
    )?;

    let alpha = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        structure,
        basis,
        overlap,
        alpha_density,
        alpha_onecenter,
        parameter_table.clone(),
    )?;
    let beta = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        structure,
        basis,
        overlap,
        beta_density,
        beta_onecenter,
        parameter_table,
    )?;

    Ok(GxtbKfockSpinResolvedAoCache { alpha, beta })
}

impl DenseFockContribution for GxtbKfockDenseFock {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn set_periodic_translation_blocks_active(&mut self, active: bool) {
        self.periodic_translation_blocks_active = active;
    }

    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        self.refresh_live_shell_charge_source_from_input(input, true)?;
        self.validate_input(input, Some(fock.len()))?;
        for spin in 0..input.nspin {
            if fock[spin].dim() != input.overlap.dim() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock Fock channel {spin} shape {:?} does not match overlap shape {:?}",
                    fock[spin].dim(),
                    input.overlap.dim()
                )));
            }
            let delta = self.production_cache_for_density_with_nspin(
                input.structure,
                input.basis,
                input.overlap.view(),
                input.density[spin].view(),
                input.nspin,
            )?;
            fock[spin] += &delta;
        }
        Ok(())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        self.refresh_live_shell_charge_source_from_input(input, true)?;
        self.validate_input(input, None)?;
        let mut energy = 0.0;
        for spin in 0..input.nspin {
            let fock = self.production_cache_for_density_with_nspin(
                input.structure,
                input.basis,
                input.overlap.view(),
                input.density[spin].view(),
                input.nspin,
            )?;
            energy += mfx_energy_from_fock(fock.view(), input.density[spin].view())?;
        }
        Ok(energy)
    }
}

/// Replay the recovered `get_kfock` AO-cache path for one density channel.
///
/// This is the public artifact boundary used by parity tests when the caller
/// supplies both the one-center source tensor and the upstream source-producer
/// table explicitly.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    onecenter_shell_tensor: Array3<Real>,
    parameter_table: GxtbParameterTable,
) -> Result<Array2<Real>> {
    let runtime = GxtbKfockDenseFock::from_onecenter_shell_tensor_and_parameter_table(
        onecenter_shell_tensor,
        parameter_table,
    )?;
    runtime.fock_matrix_for_density(structure, basis, overlap, density)
}

/// Replay the recovered `get_kfock` AO-cache path for unrestricted alpha/beta densities.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_spin_resolved_ao_cache_from_onecenter_tensor_and_parameter_table(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    alpha_density: ArrayView2<'_, Real>,
    beta_density: ArrayView2<'_, Real>,
    onecenter_shell_tensor: Array3<Real>,
    parameter_table: GxtbParameterTable,
) -> Result<GxtbKfockSpinResolvedAoCache> {
    if alpha_density.dim() != beta_density.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB unrestricted get_kfock alpha/beta density shapes differ: {:?} vs {:?}",
            alpha_density.dim(),
            beta_density.dim()
        )));
    }
    let runtime = GxtbKfockDenseFock::from_onecenter_shell_tensor_and_parameter_table(
        onecenter_shell_tensor,
        parameter_table,
    )?;
    let alpha =
        runtime.fock_matrix_for_density_with_nspin(structure, basis, overlap, alpha_density, 2)?;
    let beta =
        runtime.fock_matrix_for_density_with_nspin(structure, basis, overlap, beta_density, 2)?;
    Ok(GxtbKfockSpinResolvedAoCache { alpha, beta })
}

pub(crate) fn gxtb_kfock_default_ao_cache_scatter_indices(nao: usize) -> Result<Vec<usize>> {
    if nao == 0 {
        return Err(Error::InvalidInput(
            "g-xTB recovered get_kfock AO-cache scatter needs at least one AO".to_string(),
        ));
    }
    let target_len = nao.checked_mul(nao).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB recovered get_kfock AO-cache target length overflows for {nao} AOs"
        ))
    })?;
    let stride = nao.checked_add(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB recovered get_kfock AO-cache diagonal stride overflows for {nao} AOs"
        ))
    })?;
    let mut indices = Vec::with_capacity(nao);
    for slot in 0..nao {
        let index = slot.checked_mul(stride).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB recovered get_kfock AO-cache scatter index overflows for slot {slot}"
            ))
        })?;
        if index >= target_len {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock AO-cache scatter index {index} for slot {slot} is out of bounds for length {target_len}"
            )));
        }
        indices.push(index);
    }
    Ok(indices)
}
