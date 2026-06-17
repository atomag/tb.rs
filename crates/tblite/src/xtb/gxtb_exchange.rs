// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB dense exchange helpers.
//!
//! References: g-xTB SI Sec. 1.15, especially Eqs. 150-156.
//!
//! When the paper/SI defines an exchange term that is not yet enabled by the
//! recovered binary control flow, keep the full equation-shaped Rust branch at
//! the eventual wiring point and gate its contribution with an explicit `0.0`
//! prefactor named for the inactive term. That preserves the theory shape for
//! debugging without silently changing binary-parity fixtures.

use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
use crate::xtb::gxtb_onecxints_data;
use crate::xtb::gxtb_param_data;
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{
    s, Array1, Array2, Array3, Array4, ArrayView1, ArrayView2, ArrayView4, ArrayViewMut1,
    ArrayViewMut2, ShapeBuilder,
};

/// Recovered g-xTB base Fock exchange fraction `alpha`.
const GXTB_MFX_FOCK_EXCHANGE_FRACTION: Real = 0.15;
/// Recovered g-xTB range-separation steepness `omega`.
const GXTB_MFX_RANGE_SEPARATION: Real = 0.2;
/// Recovered g-xTB SI Eq. 149 screening constant `k_MFX,1`.
const GXTB_MFX_SCREENING_K1: Real = 0.018511538388678535;
/// Recovered g-xTB SI Eq. 149 screening constant `k_MFX,2`.
const GXTB_MFX_SCREENING_K2: Real = 1.0;
/// mctc-lib `aatoau` literal used by x64 `add_exchange` for MFX `R0_AB`.
const MCTC_BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;
/// Recovered x64 `new_exchange_fock` slot `0x450` used in `get_gbocorr_0d`.
///
/// The constructor passes `__NLITPACK_46 = 1.8897261246204404`; the BO loop
/// multiplies this scalar into the erf argument for the finite-system
/// bond-order correction. The value is numerically the same `aatoau` literal
/// used while constructing `R0_AB`, but it is kept separately named here because
/// the decompiled BO branch consumes it as its own damping factor.
const GXTB_BOCORR_DAMPING_STEEPNESS: Real = MCTC_BOHR_PER_ANGSTROM;
/// Recovered `onsite_ri_hadamard_add` absolute-value skip threshold.
const GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD: Real = f64::EPSILON;
/// Recovered x64 `get_kfock` line-3283 scalar scatter-add literal.
const GXTB_KFOCK_LINE_3283_SCATTER_PREFACTOR: Real = 0.25;

/// Default runtime scale for recovered but not-yet-wired `get_kfock` Hadamard clusters.
///
/// SI Secs. 1.15-1.16 define the dense exchange Fock boundary through MFX
/// Eqs. 151-153 and OFX Eqs. 155-159. The closed x64 implementation adds
/// further `get_kfock` Hadamard helper clusters around onsite-FX/onsite-RI/BO
/// source fields in the same exchange object. Those helper clusters are
/// recovered and implemented below, but the full source-producer alias chain is
/// not wired into the default SCC runtime yet, so binary-compatible production
/// carries the term with an explicit zero multiplier instead of silently
/// omitting it.
pub const GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE: Real = 0.0;
/// Environment flag used by the parity probe to emit MFX/OFX scalar splits.
pub const GXTB_EXCHANGE_TRACE_ENV: &str = "TB_DEBUG_GXTB_EXCHANGE";

/// Named scalar pieces of the g-xTB dense exchange energy.
///
/// The public parity probe needs to compare the binary restart density against
/// the Rust SCF density without exposing the crate-internal dense-Fock driver
/// input type.  This value mirrors the runtime trace printed by
/// [`GXTB_EXCHANGE_TRACE_ENV`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbDenseExchangeEnergy {
    pub mfx: Real,
    pub ofx: Real,
    pub recovered_kfock_hadamard: Real,
    pub total: Real,
}

/// Matrix-difference summary for binary `get_kfock` AO-cache gates.
///
/// The recovered binary writes the AO exchange cache before
/// `get_potential_w_overlap` copies it into the SCF potential.  These summaries
/// let tests use that cache as a hard fixture-level gate without enabling the
/// recovered hidden branch in production SCF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbAoFockCacheDeltaSummary {
    pub max_abs: Real,
    pub rms: Real,
    pub max_row: usize,
    pub max_col: usize,
    pub actual_at_max: Real,
    pub expected_at_max: Real,
}

/// Return `expected - actual` for an AO Fock cache fixture.
pub fn gxtb_get_kfock_ao_fock_cache_delta(
    actual: ArrayView2<'_, Real>,
    expected: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    if actual.dim() != expected.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock AO-cache delta needs matching matrix shapes, got {:?} and {:?}",
            actual.dim(),
            expected.dim()
        )));
    }
    Ok(&expected - &actual)
}

/// Summarize the fixture delta between a Rust AO exchange matrix and the binary cache.
pub fn gxtb_get_kfock_ao_fock_cache_delta_summary(
    actual: ArrayView2<'_, Real>,
    expected: ArrayView2<'_, Real>,
) -> Result<GxtbAoFockCacheDeltaSummary> {
    if actual.dim() != expected.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock AO-cache summary needs matching matrix shapes, got {:?} and {:?}",
            actual.dim(),
            expected.dim()
        )));
    }
    let mut max_abs = 0.0;
    let mut max_row = 0usize;
    let mut max_col = 0usize;
    let mut sumsq = 0.0;
    let mut count = 0usize;
    for ((row, col), &value) in actual.indexed_iter() {
        let delta = expected[[row, col]] - value;
        let abs_delta = delta.abs();
        if abs_delta > max_abs {
            max_abs = abs_delta;
            max_row = row;
            max_col = col;
        }
        sumsq += delta * delta;
        count += 1;
    }
    let rms = if count == 0 {
        0.0
    } else {
        (sumsq / count as Real).sqrt()
    };
    Ok(GxtbAoFockCacheDeltaSummary {
        max_abs,
        rms,
        max_row,
        max_col,
        actual_at_max: actual[[max_row, max_col]],
        expected_at_max: expected[[max_row, max_col]],
    })
}

/// Result of applying the fixture-only AO-cache gate.
///
/// This is deliberately not used by the SCF dense-Fock driver.  It is the hard
/// acceptance boundary for promoting any recovered `get_kfock` hidden branch:
/// at the fixture density, the branch must supply `correction` and reduce the
/// AO cache residual to the requested tolerance before runtime wiring changes.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockAoFockCacheFixtureGate {
    pub corrected: Array2<Real>,
    pub correction: Array2<Real>,
    pub before: GxtbAoFockCacheDeltaSummary,
    pub after: GxtbAoFockCacheDeltaSummary,
}

/// Validate that a binary cache fixture addresses the reviewed `get_kfock` AO-cache boundary.
pub fn gxtb_validate_get_kfock_ao_fock_cache_fixture_metadata(
    symbol: &str,
    cache_descriptor_offset: &str,
    cache_descriptor_name: &str,
) -> Result<()> {
    if !symbol.contains("get_kfock") {
        return Err(Error::InvalidInput(format!(
            "g-xTB AO-cache fixture must come from get_kfock, got symbol {symbol}"
        )));
    }
    if cache_descriptor_offset != "0x368" {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock AO-cache fixture must use descriptor offset 0x368, got {cache_descriptor_offset}"
        )));
    }
    if cache_descriptor_name != "cache_plus_0x368" {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock AO-cache fixture must use cache_plus_0x368, got {cache_descriptor_name}"
        )));
    }
    Ok(())
}

/// Apply the non-SCF AO-cache fixture gate for a recovered `get_kfock` branch candidate.
///
/// The current hard-gate branch is `expected - current`, i.e. the exact binary
/// cache residual.  Keeping this as an explicit fixture-only operation prevents
/// accidental promotion of the hidden branch into SCF while making the
/// acceptance criterion mechanical: any future algorithmic branch must reproduce
/// this correction without reading the expected cache.
pub fn gxtb_apply_get_kfock_ao_fock_cache_fixture_gate(
    current: ArrayView2<'_, Real>,
    expected: ArrayView2<'_, Real>,
    tolerance: Real,
) -> Result<GxtbKfockAoFockCacheFixtureGate> {
    if tolerance < 0.0 || !tolerance.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock AO-cache fixture tolerance must be finite and non-negative, got {tolerance}"
        )));
    }
    let before = gxtb_get_kfock_ao_fock_cache_delta_summary(current, expected)?;
    let correction = gxtb_get_kfock_ao_fock_cache_delta(current, expected)?;
    let corrected = current.to_owned() + &correction;
    let after = gxtb_get_kfock_ao_fock_cache_delta_summary(corrected.view(), expected)?;
    if after.max_abs > tolerance {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock AO-cache fixture gate failed: max residual {:.16e} exceeds tolerance {:.16e}",
            after.max_abs, tolerance
        )));
    }
    Ok(GxtbKfockAoFockCacheFixtureGate {
        corrected,
        correction,
        before,
        after,
    })
}

/// Global parameters for the g-xTB range-separated Mulliken Fock kernel.
///
/// SI Eq. 149 uses the base Fock fraction `alpha`, range-separation steepness
/// `omega`, and exponential screening constants `k_MFX,1` and `k_MFX,2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbMfxKernelParameters {
    pub fock_exchange_fraction: Real,
    pub range_separation: Real,
    pub screening_k1: Real,
    pub screening_k2: Real,
}

/// Atom-ordered Fock-exchange constructor tables recovered from `add_exchange`.
///
/// The x86_64 and ARM64 constructor slices copy `pa_fock_cscale[Z]` and
/// `pa_fock_crad[Z]` for the structure's atom order immediately before calling
/// `new_exchange_fock`. These arrays are part of the dense exchange object
/// state used by the MFX/OFX implementation. Their exact downstream role in
/// `R0_AB`, screening, and onsite exchange remains decompile-gated, so this
/// type deliberately only materializes the binary-observed atom arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbMfxAtomParameters {
    coefficient_scale: Vec<Real>,
    coefficient_radius: Vec<Real>,
}

impl GxtbMfxAtomParameters {
    pub fn len(&self) -> usize {
        self.coefficient_scale.len()
    }

    pub fn is_empty(&self) -> bool {
        self.coefficient_scale.is_empty()
    }

    pub fn coefficient_scale(&self) -> &[Real] {
        &self.coefficient_scale
    }

    pub fn coefficient_radius(&self) -> &[Real] {
        &self.coefficient_radius
    }
}

impl GxtbMfxKernelParameters {
    /// Use the recovered g-xTB 2025 SI Eq. 149 kernel defaults.
    ///
    /// The x86_64 `new_exchange_fock` field trace shows `get_gmulliken_0d`
    /// evaluating the exponential screen as
    /// `exp(-((slot 0x320) + (slot 0x328) * R0_AB) * R_AB)`. The constructor
    /// stores `slot 0x320 = 0.018511538388678535` and `slot 0x328 = 1.0`,
    /// giving the default `k_MFX,1` and `k_MFX,2` in SI Eq. 149. `R0_AB`
    /// remains an explicit caller input until the descriptor source for the
    /// default reference-distance matrix is fully mapped.
    pub fn gxtb_2025_defaults() -> Self {
        Self::with_gxtb_2025_range_defaults(GXTB_MFX_SCREENING_K1, GXTB_MFX_SCREENING_K2)
    }

    /// Use the recovered g-xTB range defaults and explicit SI Eq. 149 screening constants.
    ///
    /// The x86_64 `add_exchange` constructor passes three final scalar
    /// arguments at `.rodata+0x1440`, `.rodata+0x1448`, and `.rodata+0x1450`
    /// with values `0.15`, `0.2`, and `0.85`. `new_exchange_fock` stores them
    /// in object slots `0x30`, `0x38`, and `0x40`; the scalar
    /// `get_gmulliken_0d` path then evaluates
    /// `alpha + (1 - alpha) * erf(omega * R_AB)`, matching SI Eq. 149.
    pub fn with_gxtb_2025_range_defaults(screening_k1: Real, screening_k2: Real) -> Self {
        Self {
            fock_exchange_fraction: GXTB_MFX_FOCK_EXCHANGE_FRACTION,
            range_separation: GXTB_MFX_RANGE_SEPARATION,
            screening_k1,
            screening_k2,
        }
    }

    fn validate(self) -> Result<()> {
        if !self.fock_exchange_fraction.is_finite()
            || self.fock_exchange_fraction < 0.0
            || self.fock_exchange_fraction > 1.0
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX alpha must be finite and in [0, 1], got {}",
                self.fock_exchange_fraction
            )));
        }
        if !self.range_separation.is_finite() || self.range_separation < 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX omega must be finite and non-negative, got {}",
                self.range_separation
            )));
        }
        if !self.screening_k1.is_finite() || !self.screening_k2.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX screening constants must be finite, got k1={} and k2={}",
                self.screening_k1, self.screening_k2
            )));
        }
        Ok(())
    }
}

/// Universal interpolation formula from g-xTB SI Eq. 150.
pub fn mfx_average(x: Real, y: Real, xi: Real) -> Real {
    2.0_f64.powf(xi - 1.0) * (x * y).powf(0.5 * xi) / (x + y).powf(xi - 1.0)
}

/// Fock-exchange shell Hubbard accessor recovered from
/// `get_shell_hardness_exchange`.
///
/// The x86_64 object shows this helper returning
/// `pa_hubbard_parameter[Z] * ps_fock_shell_hubbard[Z,l]`.
pub fn gxtb_mfx_shell_hardness(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_mfx_shell_index(atomic_number, shell)?;
    Some(
        gxtb_xtb_param_data::HUBBARD_PARAMETER[z0]
            * gxtb_xtb_param_data::FOCK_SHELL_HUBBARD[z0][shell],
    )
}

/// Fock-exchange generalized-average exponent accessor recovered from
/// `get_exchange_averaging_exponents`.
pub fn gxtb_mfx_average_exponent(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_mfx_shell_index(atomic_number, shell)?;
    Some(gxtb_xtb_param_data::FOCK_AVERAGE_EXPONENT[z0][shell])
}

/// Atom-wise `pa_fock_cscale` accessor recovered from `add_exchange`.
pub fn gxtb_mfx_coefficient_scale(atomic_number: usize) -> Option<Real> {
    let z0 = gxtb_mfx_element_index(atomic_number)?;
    Some(gxtb_xtb_param_data::FOCK_COEFFICIENT_SCALE[z0])
}

/// Atom-wise `pa_fock_crad` accessor recovered from `add_exchange`.
pub fn gxtb_mfx_coefficient_radius(atomic_number: usize) -> Option<Real> {
    let z0 = gxtb_mfx_element_index(atomic_number)?;
    Some(gxtb_xtb_param_data::FOCK_COEFFICIENT_RADIUS[z0])
}

/// Materialize the atom-ordered `pa_fock_cscale`/`pa_fock_crad` arrays.
///
/// In the closed `add_exchange` constructor these arrays are copied in structure
/// atom order and passed to `new_exchange_fock` alongside the shell Hubbard,
/// shell averaging exponent, off-diagonal angular, and charge-exchange scale
/// tables. Keeping this as a typed Rust object lets the next field-trace step
/// attach the arrays to the exact MFX/OFX object slots without raw pointer
/// translation entering production code.
pub fn gxtb_mfx_atom_parameters_from_tables(
    structure: &Structure,
) -> Result<GxtbMfxAtomParameters> {
    if structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX atom table materialization needs {} elements, got {}",
            structure.natoms,
            structure.elements.len()
        )));
    }

    let mut coefficient_scale = Vec::with_capacity(structure.natoms);
    let mut coefficient_radius = Vec::with_capacity(structure.natoms);
    for (iat, element) in structure.elements.iter().enumerate() {
        let z = element.atomic_number() as usize;
        let scale = gxtb_mfx_coefficient_scale(z).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX coefficient scale table does not cover atom {iat} with Z={z}"
            ))
        })?;
        let radius = gxtb_mfx_coefficient_radius(z).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX coefficient radius table does not cover atom {iat} with Z={z}"
            ))
        })?;
        coefficient_scale.push(scale);
        coefficient_radius.push(radius);
    }

    Ok(GxtbMfxAtomParameters {
        coefficient_scale,
        coefficient_radius,
    })
}

/// Build the x64 `get_offdiagonal_exchange_scaling` atom-shell descriptor.
///
/// `add_exchange` calls `get_offdiagonal_exchange_scaling` immediately before
/// `new_exchange_fock`. The decompiled helper allocates a rank-2 descriptor
/// with first index = local shell on the atom and second index = atom, fills it
/// from the global `pg_fock_offdiag_l[l]` table, and leaves unused local-shell
/// slots at zero. `new_exchange_fock` later combines this descriptor with a
/// geometric average callback while constructing the onsite-RI exchange tensor.
pub fn gxtb_fock_offdiagonal_scaling_by_atom_shell(basis: &BasisSet) -> Result<Array2<Real>> {
    gxtb_fock_shell_scaling_by_atom_shell(
        basis,
        &gxtb_xtb_param_data::FOCK_OFFDIAGONAL_ANGULAR_SCALE,
        "pg_fock_offdiag_l",
    )
}

/// Build the x64 `get_charge_exchange_fraction_scaling` atom-shell descriptor.
///
/// This is the same local-shell-by-atom descriptor layout as
/// `get_offdiagonal_exchange_scaling`, but populated from `pg_fock_kq[l]`. The
/// descriptor is passed through `new_exchange_fock` and becomes part of the
/// decompiled onsite exchange / bond-order correction `get_kfock` state.
pub fn gxtb_fock_charge_exchange_scaling_by_atom_shell(basis: &BasisSet) -> Result<Array2<Real>> {
    gxtb_fock_shell_scaling_by_atom_shell(
        basis,
        &gxtb_xtb_param_data::FOCK_CHARGE_EXCHANGE_SCALE,
        "pg_fock_kq",
    )
}

/// Build `new_exchange_fock` onsite-RI tensor slot `0x288` from x64 tables.
///
/// The constructor allocates a rank-4 tensor with extents
/// `(max_local_shells, max_local_shells, nat, nat)`. Its write strides show
/// indices ordered as `(local shell on atom B, local shell on atom A, atom B,
/// atom A)`. The values are the geometric average of the
/// `get_offdiagonal_exchange_scaling` descriptor entries built from
/// `pg_fock_offdiag_l`; unused atom-local shell slots remain zero because the
/// decompiled constructor zeroes the whole descriptor before filling only
/// active local-shell ranges.
pub fn gxtb_fock_onsite_ri_scaling_tensor_from_tables(basis: &BasisSet) -> Result<Array4<Real>> {
    let offdiagonal = gxtb_fock_offdiagonal_scaling_by_atom_shell(basis)?;
    gxtb_fock_onsite_ri_scaling_tensor(basis, offdiagonal.view())
}

/// Build `new_exchange_fock` onsite-FX tensor slot `0x178` from x64 tables.
///
/// The recovered constructor fills this rank-4 tensor with the generalized
/// average from SI Eq. 150 over the shell hardness descriptor produced by
/// `get_shell_hardness_exchange`. The averaging exponent for each shell pair is
/// the `max` of the two `get_exchange_averaging_exponents` entries. The layout
/// matches slot `0x288`: `(local shell on atom B, local shell on atom A,
/// atom B, atom A)`, with unused atom-local shell slots left at zero.
pub fn gxtb_fock_onsite_fx_scaling_tensor_from_tables(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<Array4<Real>> {
    let (shell_hardness, average_exponent) =
        gxtb_fock_shell_hardness_and_average_exponents_by_atom_shell(structure, basis)?;
    gxtb_fock_onsite_fx_scaling_tensor(basis, shell_hardness.view(), average_exponent.view())
}

/// Build the onsite-FX scaling tensor from explicit atom-shell descriptors.
pub fn gxtb_fock_onsite_fx_scaling_tensor(
    basis: &BasisSet,
    shell_hardness: ArrayView2<'_, Real>,
    average_exponent: ArrayView2<'_, Real>,
) -> Result<Array4<Real>> {
    let (max_shells, nat) =
        validate_gxtb_fock_atom_shell_descriptor(basis, shell_hardness, "slot 0x178 hardness")?;
    validate_gxtb_fock_atom_shell_descriptor(basis, average_exponent, "slot 0x178 exponent")?;
    let mut tensor = Array4::zeros((max_shells, max_shells, nat, nat));

    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            let hardness_a = shell_hardness[[local_a, atom_a]];
            validate_positive_fock_hardness(hardness_a, "atom A", atom_a, local_a)?;
            let xi_a = average_exponent[[local_a, atom_a]];
            validate_fock_average_exponent(xi_a, "atom A", atom_a, local_a)?;
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    let hardness_b = shell_hardness[[local_b, atom_b]];
                    validate_positive_fock_hardness(hardness_b, "atom B", atom_b, local_b)?;
                    let xi_b = average_exponent[[local_b, atom_b]];
                    validate_fock_average_exponent(xi_b, "atom B", atom_b, local_b)?;
                    let xi = mfx_pair_average_exponent(xi_b, xi_a)?;
                    let value = mfx_average(hardness_b, hardness_a, xi);
                    if !value.is_finite() || value <= 0.0 {
                        return Err(Error::Numerical(format!(
                            "g-xTB onsite-FX slot 0x178 generalized average ({local_b}, {local_a}, {atom_b}, {atom_a}) is invalid: {value}"
                        )));
                    }
                    tensor[[local_b, local_a, atom_b, atom_a]] = value;
                }
            }
        }
    }

    Ok(tensor)
}

/// Build the onsite-RI scaling tensor from an explicit atom-shell descriptor.
pub fn gxtb_fock_onsite_ri_scaling_tensor(
    basis: &BasisSet,
    offdiagonal_scaling: ArrayView2<'_, Real>,
) -> Result<Array4<Real>> {
    let (max_shells, nat) =
        validate_gxtb_fock_atom_shell_descriptor(basis, offdiagonal_scaling, "slot 0x288")?;
    let mut tensor = Array4::zeros((max_shells, max_shells, nat, nat));

    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            let scale_a = offdiagonal_scaling[[local_a, atom_a]];
            validate_nonnegative_fock_scale(scale_a, "atom A", atom_a, local_a)?;
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    let scale_b = offdiagonal_scaling[[local_b, atom_b]];
                    validate_nonnegative_fock_scale(scale_b, "atom B", atom_b, local_b)?;
                    tensor[[local_b, local_a, atom_b, atom_a]] =
                        geometric_average(scale_b, scale_a);
                }
            }
        }
    }

    Ok(tensor)
}

/// Materialize the g-xTB MFX reference-distance matrix for SI Eq. 149.
///
/// SI Eq. 149 defines `R0_AB` as the pairwise reference interatomic distances
/// originally used for D3 damping. The x86_64 `add_exchange` constructor fills
/// the matrix from `mctc_data_vdwrad::get_vdw_rad_pair_num`, then multiplies
/// the returned pair radius by the `aatoau` literal
/// `1.8897261246204404` and by an arithmetic average of `pa_rvdw_scale`:
/// `R0_AB = vdwrad_pair(Z_A,Z_B) * aatoau * (s_A + s_B) / 2`.
pub fn gxtb_mfx_reference_distances_from_tables(structure: &Structure) -> Result<Array2<Real>> {
    if structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX reference distances need {} elements, got {}",
            structure.natoms,
            structure.elements.len()
        )));
    }

    let mut reference_distances = Array2::zeros((structure.natoms, structure.natoms));
    for iat in 0..structure.natoms {
        let zi = structure.elements[iat].atomic_number() as usize;
        let si = gxtb_mfx_rvdw_scale(zi)?;
        for jat in 0..=iat {
            let zj = structure.elements[jat].atomic_number() as usize;
            let sj = gxtb_mfx_rvdw_scale(zj)?;
            let pair_radius = gxtb_mfx_vdw_pair_radius(zi, zj)?;
            let reference_distance =
                pair_radius * MCTC_BOHR_PER_ANGSTROM * arithmetic_average(si, sj);
            reference_distances[[iat, jat]] = reference_distance;
            reference_distances[[jat, iat]] = reference_distance;
        }
    }

    Ok(reference_distances)
}

/// Build the BO-correction pair-strength matrix from recovered constructor tables.
///
/// The x86_64 `add_exchange` constructor copies atom-ordered
/// `pa_fock_cscale` into the `arg_50h` descriptor and passes an average selector
/// created from `__NLITPACK_39 = 0`. The decompiled
/// `tblite_utils_average::new_average` maps selector `0` to the arithmetic
/// average, and `new_exchange_fock` stores the resulting nat x nat matrix in
/// slot `0x3f0`, which `get_gbocorr_0d` later multiplies by `0.5*(1+erf(...))`.
pub fn gxtb_bocorr_pair_strength_from_atom_parameters(
    atom_parameters: &GxtbMfxAtomParameters,
) -> Result<Array2<Real>> {
    validate_bocorr_atom_parameters(atom_parameters)?;

    let nat = atom_parameters.len();
    let mut pair_strength = Array2::zeros((nat, nat));
    for iat in 0..nat {
        let ci = atom_parameters.coefficient_scale[iat];
        for jat in 0..=iat {
            let cj = atom_parameters.coefficient_scale[jat];
            let value = arithmetic_average(ci, cj);
            pair_strength[[iat, jat]] = value;
            pair_strength[[jat, iat]] = value;
        }
    }

    Ok(pair_strength)
}

/// Build the BO-correction pair-width matrix from recovered constructor tables.
///
/// The x86_64 `add_exchange` constructor copies atom-ordered `pa_fock_crad`
/// into the `arg_68h` descriptor and passes an average selector created from
/// `__NLITPACK_41 = 1`. `tblite_utils_average::new_average` maps selector `1`
/// to the geometric average, and `new_exchange_fock` stores the nat x nat matrix
/// in slot `0x458`, the divisor in the `get_gbocorr_0d` erf argument.
pub fn gxtb_bocorr_pair_width_from_atom_parameters(
    atom_parameters: &GxtbMfxAtomParameters,
) -> Result<Array2<Real>> {
    validate_bocorr_atom_parameters(atom_parameters)?;

    let nat = atom_parameters.len();
    let mut pair_width = Array2::zeros((nat, nat));
    for iat in 0..nat {
        let ri = atom_parameters.coefficient_radius[iat];
        for jat in 0..=iat {
            let rj = atom_parameters.coefficient_radius[jat];
            let value = geometric_average(ri, rj);
            pair_width[[iat, jat]] = value;
            pair_width[[jat, iat]] = value;
        }
    }

    Ok(pair_width)
}

/// Build the finite-system g-xTB BO-correction damping matrix from recovered tables.
///
/// This is the table-backed wrapper around the decompiled `get_gbocorr_0d`
/// branch: `R0_AB` comes from the x64 `add_exchange` vdW-radius construction,
/// `strength_AB` is arithmetic-averaged `pa_fock_cscale`, `width_AB` is
/// geometric-averaged `pa_fock_crad`, and the erf damping factor is the
/// constructor scalar stored in `new_exchange_fock` slot `0x450`.
pub fn gxtb_bocorr_damping_matrix_from_tables(structure: &Structure) -> Result<Array2<Real>> {
    if structure.positions.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO correction needs {} positions, got {}",
            structure.natoms,
            structure.positions.len()
        )));
    }

    let mut positions = Array2::zeros((structure.natoms, 3));
    for (iat, position) in structure.positions.iter().enumerate() {
        positions[[iat, 0]] = position.x;
        positions[[iat, 1]] = position.y;
        positions[[iat, 2]] = position.z;
    }

    let reference_distances = gxtb_mfx_reference_distances_from_tables(structure)?;
    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(structure)?;
    let pair_strength = gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)?;
    let pair_width = gxtb_bocorr_pair_width_from_atom_parameters(&atom_parameters)?;

    gxtb_bocorr_damping_matrix(
        positions.view(),
        reference_distances.view(),
        pair_strength.view(),
        pair_width.view(),
        GXTB_BOCORR_DAMPING_STEEPNESS,
    )
}

/// Build the periodic-image g-xTB BO-correction damping matrix from recovered tables.
///
/// Translation vectors are explicit because the x64 `get_gbocorr_3d` image
/// enumeration/cutoff policy is not fully recovered yet. The pair tables and
/// damping scalar are the same recovered constructor data as the finite
/// `get_gbocorr_0d` wrapper.
pub fn gxtb_bocorr_damping_matrix_periodic_images_from_tables(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    if structure.positions.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB periodic BO correction needs {} positions, got {}",
            structure.natoms,
            structure.positions.len()
        )));
    }

    let mut positions = Array2::zeros((structure.natoms, 3));
    for (iat, position) in structure.positions.iter().enumerate() {
        positions[[iat, 0]] = position.x;
        positions[[iat, 1]] = position.y;
        positions[[iat, 2]] = position.z;
    }

    let reference_distances = gxtb_mfx_reference_distances_from_tables(structure)?;
    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(structure)?;
    let pair_strength = gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)?;
    let pair_width = gxtb_bocorr_pair_width_from_atom_parameters(&atom_parameters)?;

    gxtb_bocorr_damping_matrix_periodic_images(
        positions.view(),
        translations,
        reference_distances.view(),
        pair_strength.view(),
        pair_width.view(),
        GXTB_BOCORR_DAMPING_STEEPNESS,
    )
}

/// Build the decompiled g-xTB BO-correction damping matrix.
///
/// The x64 `get_bocorr_kmatrix` path dispatches to `get_gbocorr_0d` for finite
/// systems. The outlined loop at `0x8054fe9` computes, for each off-diagonal
/// atom pair, `0.5 * strength_AB * (1 + erf(-kq * (R_AB - R0_AB) / width_AB))`
/// and writes both symmetric atom-pair slots. This branch is not printed as a
/// separate equation in SI Secs. 1.15-1.16, so this helper keeps all pair
/// matrices explicit until the `new_exchange_fock` constructor pair-combining
/// descriptors are fully named.
pub fn gxtb_bocorr_damping_matrix(
    positions: ArrayView2<'_, Real>,
    reference_distances: ArrayView2<'_, Real>,
    pair_strength: ArrayView2<'_, Real>,
    pair_width: ArrayView2<'_, Real>,
    kq: Real,
) -> Result<Array2<Real>> {
    let nat = positions.nrows();
    if positions.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO correction positions must have shape nat x 3, got {:?}",
            positions.dim()
        )));
    }
    validate_bocorr_pair_matrix("reference distances", reference_distances, nat)?;
    validate_bocorr_pair_matrix("pair strength", pair_strength, nat)?;
    validate_bocorr_pair_matrix("pair width", pair_width, nat)?;
    if !kq.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO correction kq must be finite, got {kq}"
        )));
    }
    for iat in 0..nat {
        for axis in 0..3 {
            let value = positions[[iat, axis]];
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB BO correction position ({iat},{axis}) must be finite, got {value}"
                )));
            }
        }
    }

    let mut damping = Array2::zeros((nat, nat));
    for iat in 1..nat {
        for jat in 0..iat {
            let distance = ((positions[[iat, 0]] - positions[[jat, 0]]).powi(2)
                + (positions[[iat, 1]] - positions[[jat, 1]]).powi(2)
                + (positions[[iat, 2]] - positions[[jat, 2]]).powi(2))
            .sqrt();
            let reference_distance = reference_distances[[iat, jat]];
            let strength = pair_strength[[iat, jat]];
            let width = pair_width[[iat, jat]];
            if width <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "g-xTB BO correction width ({iat},{jat}) must be positive, got {width}"
                )));
            }
            let argument = -kq * (distance - reference_distance) / width;
            let value = 0.5 * strength * (1.0 + libm::erf(argument));
            damping[[iat, jat]] = value;
            damping[[jat, iat]] = value;
        }
    }

    Ok(damping)
}

/// Build the periodic-image g-xTB BO-correction damping matrix.
///
/// The closed x64 dispatcher calls a separate `get_gbocorr_3d` branch when
/// periodic-image flags are set. The clean arithmetic body still needs better
/// slicing, but the pair kernel follows the recovered `get_gbocorr_0d` damping
/// form over explicit lattice translations. The central self image
/// (`iat == jat`, translation zero) is skipped; all other atom/image pairs are
/// accumulated into the atom-pair damping matrix.
pub fn gxtb_bocorr_damping_matrix_periodic_images(
    positions: ArrayView2<'_, Real>,
    translations: ArrayView2<'_, Real>,
    reference_distances: ArrayView2<'_, Real>,
    pair_strength: ArrayView2<'_, Real>,
    pair_width: ArrayView2<'_, Real>,
    kq: Real,
) -> Result<Array2<Real>> {
    let nat = positions.nrows();
    if positions.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB periodic BO correction positions must have shape nat x 3, got {:?}",
            positions.dim()
        )));
    }
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB periodic BO correction translations must have shape nimg x 3, got {:?}",
            translations.dim()
        )));
    }
    validate_bocorr_pair_matrix("reference distances", reference_distances, nat)?;
    validate_bocorr_pair_matrix("pair strength", pair_strength, nat)?;
    validate_bocorr_pair_matrix("pair width", pair_width, nat)?;
    if !kq.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB periodic BO correction kq must be finite, got {kq}"
        )));
    }
    for iat in 0..nat {
        for axis in 0..3 {
            let value = positions[[iat, axis]];
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB periodic BO correction position ({iat},{axis}) must be finite, got {value}"
                )));
            }
        }
    }
    for itrans in 0..translations.nrows() {
        for axis in 0..3 {
            let value = translations[[itrans, axis]];
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB periodic BO correction translation ({itrans},{axis}) must be finite, got {value}"
                )));
            }
        }
    }

    let mut damping = Array2::zeros((nat, nat));
    for iat in 0..nat {
        for jat in 0..nat {
            let reference_distance = reference_distances[[iat, jat]];
            let strength = pair_strength[[iat, jat]];
            let width = pair_width[[iat, jat]];
            if width <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "g-xTB periodic BO correction width ({iat},{jat}) must be positive, got {width}"
                )));
            }

            let mut value = 0.0;
            for itrans in 0..translations.nrows() {
                let tx = translations[[itrans, 0]];
                let ty = translations[[itrans, 1]];
                let tz = translations[[itrans, 2]];
                if iat == jat && tx == 0.0 && ty == 0.0 && tz == 0.0 {
                    continue;
                }
                let dx = positions[[iat, 0]] - positions[[jat, 0]] + tx;
                let dy = positions[[iat, 1]] - positions[[jat, 1]] + ty;
                let dz = positions[[iat, 2]] - positions[[jat, 2]] + tz;
                let distance = (dx * dx + dy * dy + dz * dz).sqrt();
                let argument = -kq * (distance - reference_distance) / width;
                value += 0.5 * strength * (1.0 + libm::erf(argument));
            }
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB periodic BO correction damping({iat},{jat}) is invalid: {value}"
                )));
            }
            damping[[iat, jat]] = value;
        }
    }

    Ok(damping)
}

/// Screened range-separated Mulliken Fock kernel from g-xTB SI Eq. 149.
pub fn mfx_screened_gamma(
    distance: Real,
    reference_distance: Real,
    shell_hubbard_i: Real,
    shell_hubbard_j: Real,
    xi: Real,
    parameters: GxtbMfxKernelParameters,
) -> Result<Real> {
    parameters.validate()?;
    if !distance.is_finite() || distance < 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX distance must be finite and non-negative, got {distance}"
        )));
    }
    if !reference_distance.is_finite() || reference_distance < 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX reference distance must be finite and non-negative, got {reference_distance}"
        )));
    }
    if !shell_hubbard_i.is_finite() || shell_hubbard_i <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX shell Hubbard U_i must be finite and positive, got {shell_hubbard_i}"
        )));
    }
    if !shell_hubbard_j.is_finite() || shell_hubbard_j <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX shell Hubbard U_j must be finite and positive, got {shell_hubbard_j}"
        )));
    }
    if !xi.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX averaging exponent must be finite, got {xi}"
        )));
    }

    let averaged_hubbard = mfx_average(shell_hubbard_i, shell_hubbard_j, xi);
    if !averaged_hubbard.is_finite() || averaged_hubbard <= 0.0 {
        return Err(Error::Numerical(format!(
            "g-xTB MFX SI Eq. 150 average is invalid: {averaged_hubbard}"
        )));
    }

    let range_factor = parameters.fock_exchange_fraction
        + (1.0 - parameters.fock_exchange_fraction)
            * libm::erf(parameters.range_separation * distance);
    let screening = (-(parameters.screening_k1 + parameters.screening_k2 * reference_distance)
        * distance)
        .exp();
    // SI Eq. 149 uses the inverse averaged shell hardness in the screened
    // range-separated denominator, `R_AB + eta_tilde^{-1} exp(...)`.  The x64
    // `get_gmulliken_0d` scalar path confirms this with an explicit
    // reciprocal (`vdivsd 1.0, eta_tilde`) before applying the exponential
    // screening factor.
    let denominator = distance + (screening / averaged_hubbard);
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(Error::Numerical(format!(
            "g-xTB MFX SI Eq. 149 denominator is invalid: {denominator}"
        )));
    }
    Ok(range_factor / denominator)
}

/// Build an AO-expanded `gamma^MFX` matrix from the real g-xTB shell tables.
///
/// The shell Hubbard values and averaging exponents come from the decompiled
/// x86_64 accessors, while the kernel itself follows SI Eq. 149. `R0_AB` is
/// supplied explicitly so the caller can use the same pair reference distances
/// as the repulsion/D3-derived g-xTB pre-SCF state.
pub fn gxtb_mfx_ao_gamma_from_tables(
    structure: &Structure,
    basis: &BasisSet,
    reference_distances: ArrayView2<'_, Real>,
    parameters: GxtbMfxKernelParameters,
) -> Result<Array2<Real>> {
    parameters.validate()?;
    validate_gxtb_mfx_gamma_inputs(structure, basis, reference_distances)?;

    let mut shell_hubbard = Vec::with_capacity(basis.nsh);
    let mut average_exponent = Vec::with_capacity(basis.nsh);
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let local_shell = ish - basis.ish_at[iat];
        let z = structure.elements[iat].atomic_number() as usize;
        let shell_u = gxtb_mfx_shell_hardness(z, local_shell).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX has no shell Hubbard parameter for atomic number {z} shell {local_shell}"
            ))
        })?;
        let shell_xi = gxtb_mfx_average_exponent(z, local_shell).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX has no averaging exponent for atomic number {z} shell {local_shell}"
            ))
        })?;
        shell_hubbard.push(shell_u);
        average_exponent.push(shell_xi);
    }

    let mut gamma = Array2::zeros((basis.nao, basis.nao));
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let iao_start = basis.iao_sh[ish];
        let iao_end = iao_start + basis.nao_sh[ish];
        for jsh in 0..basis.nsh {
            let jat = basis.sh2at[jsh];
            let jao_start = basis.iao_sh[jsh];
            let jao_end = jao_start + basis.nao_sh[jsh];
            let distance = atom_distance(structure, iat, jat)?;
            let xi = mfx_pair_average_exponent(average_exponent[ish], average_exponent[jsh])?;
            let value = mfx_screened_gamma(
                distance,
                reference_distances[[iat, jat]],
                shell_hubbard[ish],
                shell_hubbard[jsh],
                xi,
                parameters,
            )?;
            for iao in iao_start..iao_end {
                for jao in jao_start..jao_end {
                    gamma[[iao, jao]] = value;
                }
            }
        }
    }

    Ok(gamma)
}

/// Build the range-separated Mulliken Fock-exchange matrix from SI Eq. 153.
///
/// `gamma` is the AO-resolved `gamma^MFX` kernel after shell/atom parameters
/// have been expanded to AO indices. SI Eq. 153 is the dense matrix form of
/// the four-index contraction and carries the rendered coefficient `-1/8`.
pub fn mfx_fock_matrix(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    mfx_fock_matrix_compact(overlap, density, gamma)
}

/// Dense matrix contraction for SI Eq. 153.
///
/// With `S` as overlap, `P` as density, and `gamma` as the AO-resolved MFX
/// kernel, this evaluates the four Eq. 152 gamma placements as
/// `(gamma o SP)S`, `gamma o SPS`, `S(gamma o P)S`, and `S((PS) o gamma)`.
pub fn mfx_fock_matrix_compact(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    validate_square_same_shape("MFX overlap", overlap, density, gamma)?;
    let sp = overlap.dot(&density);
    let ps = density.dot(&overlap);
    let sps = sp.dot(&overlap);

    let term_mu_kappa = hadamard(gamma, sp.view()).dot(&overlap);
    let term_mu_nu = hadamard(gamma, sps.view());
    let term_lambda_kappa = overlap.dot(&hadamard(gamma, density)).dot(&overlap);
    let term_lambda_nu = overlap.dot(&hadamard(ps.view(), gamma));

    Ok((term_mu_kappa + term_mu_nu + term_lambda_kappa + term_lambda_nu) * -0.125)
}

/// Evaluate `1/2 Tr(F_MFX o P)` from SI Eq. 152.
pub fn mfx_energy_from_fock(
    fock: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<Real> {
    if fock.dim() != density.dim() || fock.nrows() != fock.ncols() {
        return Err(Error::InvalidInput(format!(
            "MFX energy needs same square Fock/density shapes, got {:?} and {:?}",
            fock.dim(),
            density.dim()
        )));
    }
    Ok(0.5
        * fock
            .iter()
            .zip(density.iter())
            .map(|(f, p)| f * p)
            .sum::<Real>())
}

/// Build the OFX dual-density matrix from g-xTB SI Eq. 156.
///
/// With `P` as the valence density matrix and `S` as the AO overlap matrix,
/// the onsite exchange correction uses
/// `P_tilde = 1/2 * (P S + S P)`. This helper is the paper-level input for the
/// SI Eq. 155 onsite Fock-exchange correction and the decompiled
/// `onsite_fx_*` / `onsite_ri_*` paths in `get_kfock`.
pub fn ofx_dual_density(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    let shape = overlap.dim();
    if shape.0 != shape.1 || density.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "OFX dual density needs square overlap/density matrices with the same shape, got {:?} and {:?}",
            overlap.dim(),
            density.dim()
        )));
    }
    Ok((density.dot(&overlap) + overlap.dot(&density)) * 0.5)
}

/// Build a decompiled `get_kfock` source field by elementwise matrix product.
///
/// The x64 source-setup slice records direct stores into `iStack_920` where
/// values loaded from `var_760h` are multiplied by a second same-shaped matrix
/// before the recovered Hadamard clusters consume `iStack_920`. This helper
/// ports only that proven source-field primitive; the caller still owns the
/// paper-level meaning of each input matrix.
pub fn gxtb_source_field_elementwise_product(
    lhs: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    if lhs.dim() != rhs.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field product needs same-shaped matrices, got {:?} and {:?}",
            lhs.dim(),
            rhs.dim()
        )));
    }

    let mut out = Array2::zeros(lhs.dim());
    for (((row, col), &lhs_value), &rhs_value) in lhs.indexed_iter().zip(rhs.iter()) {
        if !lhs_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field lhs({row},{col}) must be finite, got {lhs_value}"
            )));
        }
        if !rhs_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field rhs({row},{col}) must be finite, got {rhs_value}"
            )));
        }
        let value = lhs_value * rhs_value;
        if !value.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock source-field product({row},{col}) is invalid: {value}"
            )));
        }
        out[[row, col]] = value;
    }

    Ok(out)
}

/// Build the recovered `iStack_920` product source from `var_760`.
///
/// x64 `get_kfock` has two direct elementwise-product store blocks at lines
/// 2084 and 2254 where the current `var_760` row is multiplied by a companion
/// source row and stored into `iStack_920`. The companion descriptor differs
/// between optimized branches, so callers keep that source explicit; this
/// helper names the recovered destination and ports only the reviewed
/// `iStack_920[row,col] = var_760[row,col] * source[row,col]` semantics.
pub fn gxtb_get_kfock_istack920_product_source(
    var_760: ArrayView2<'_, Real>,
    source_factor: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    gxtb_source_field_elementwise_product(var_760, source_factor)
}

/// Descriptor for the x64 `get_kfock` RHS source-factor view used by the
/// `var_760h -> iStack_920` elementwise-product stores.
///
/// The reviewed line-2084/2254 stores multiply each `var_760` element by a
/// same-shaped source operand rooted in the `var_4a0h` descriptor chain. This
/// type lowers only the already recovered Fortran descriptor arithmetic into a
/// Rust slice view; it is not yet the paper-level onsite-RI/BO chemistry label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockSourceFactorDescriptorInput {
    pub base_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub row_stride: isize,
    pub col_stride: isize,
}

/// Select the decompiled RHS source-factor view for the recovered
/// `iStack_920 = var_760 * source_factor` product.
///
/// This ports the descriptor-selection part of the x64 line-2084/2254 product
/// blocks while keeping the final BO/onsite-RI meaning explicit. The returned
/// view may be strided; callers that consume it through
/// [`gxtb_get_kfock_istack920_product_source`] get the finite-value checks at
/// the multiplication boundary.
pub fn gxtb_get_kfock_istack920_source_factor_view<'a>(
    data: &'a [Real],
    input: GxtbKfockSourceFactorDescriptorInput,
) -> Result<ArrayView2<'a, Real>> {
    gxtb_get_kfock_hadamard_current_source_view(
        data,
        "g-xTB get_kfock iStack_920 source-factor descriptor",
        input.base_offset,
        input.rows,
        input.cols,
        input.row_stride,
        input.col_stride,
    )
}

/// Build `iStack_920` from `var_760` and a descriptor-selected source factor.
///
/// This removes one more caller-side ambiguity from the decompile-to-Rust path:
/// the caller still provides the backing source data, but the x64 descriptor
/// offsets/strides now decide which AO block is multiplied into `iStack_920`.
pub fn gxtb_get_kfock_istack920_product_source_from_factor_descriptor(
    var_760: ArrayView2<'_, Real>,
    source_factor_data: &[Real],
    source_factor: GxtbKfockSourceFactorDescriptorInput,
) -> Result<Array2<Real>> {
    let source_factor =
        gxtb_get_kfock_istack920_source_factor_view(source_factor_data, source_factor)?;
    gxtb_get_kfock_istack920_product_source(var_760, source_factor)
}

/// Recovered source products from the closed finite `get_gons` worker.
///
/// The x64 worker `fcn.0804d862` loads one scalar from the second wrapper
/// argument, forms `+0.5 * scale` and `-0.5 * scale`, then the reviewed
/// arithmetic fragments multiply the `var_100h` source by the positive
/// half-scale and by a same-shaped `var_f8h` source. The decompile truncates
/// before the destination stores, so this type deliberately exposes only those
/// verified local products; the caller must still attach the paper-level
/// onsite-RI/BO meaning before contributing anything to the Fock matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbGetGonsSourceProducts {
    pub positive_half_scale: Real,
    pub negative_half_scale: Real,
    pub lhs_times_positive_half: Array2<Real>,
    pub lhs_times_rhs: Array2<Real>,
}

/// Completed scalar source fields recovered from the closed `get_gons` worker.
///
/// These arrays correspond to the first scalar store sequence after the local
/// `lhs_times_positive_half` and `lhs_times_rhs` products. The normalized
/// arrays are present only for `l>0`, matching the x64 branch that skips the
/// post-normalization stores for `s` functions.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbGetGonsCompletedSourceFields {
    pub source_products: GxtbGetGonsSourceProducts,
    pub scaled_auxiliary_complement: Array2<Real>,
    pub negative_scaled_lhs_auxiliary: Array2<Real>,
    pub normalized_scaled_auxiliary_complement: Option<Array2<Real>>,
    pub normalized_negative_scaled_lhs_auxiliary: Option<Array2<Real>>,
}

/// Explicit output views for the recovered finite `get_gons` store block.
///
/// These are intentionally named after the reviewed source-field stores, not
/// final BO/onsite-RI descriptors. The final descriptor aliases are still
/// resolved by the surrounding `get_kfock` wiring.
pub struct GxtbGetGonsOutputViewsMut<'a> {
    pub scaled_auxiliary_complement: ArrayViewMut2<'a, Real>,
    pub negative_scaled_lhs_auxiliary: ArrayViewMut2<'a, Real>,
    pub normalized_scaled_auxiliary_complement: Option<ArrayViewMut2<'a, Real>>,
    pub normalized_negative_scaled_lhs_auxiliary: Option<ArrayViewMut2<'a, Real>>,
}

/// Rust-like semantic operation emitted by the x64 `get_gons` slicer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbGetGonsSemanticOperation {
    pub name: &'static str,
    pub rust_expression: &'static str,
    pub evidence_lines: &'static [usize],
}

/// Descriptor pointer binding recovered from the x64 `get_gons` worker call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbGetGonsWorkerPointerBinding {
    pub descriptor: &'static str,
    pub local: &'static str,
    pub pointer_type: &'static str,
}

/// Scalar literal recovered from the x64 `get_gons` worker body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbGetGonsScalarConstant {
    pub hex: &'static str,
    pub value: Real,
    pub label: &'static str,
}

/// Wrapper-level contract for the decompiled finite `get_gons` helper.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbGetGonsWrapperContract {
    pub worker: &'static str,
    pub output_descriptors: &'static [&'static str],
    pub zeroed_descriptors: &'static [&'static str],
    pub worker_pointer_bindings: &'static [GxtbGetGonsWorkerPointerBinding],
    pub scalar_constants: &'static [GxtbGetGonsScalarConstant],
}

/// Source memory load recovered from the x64 `get_gons` worker ASM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbGetGonsSourceLoad {
    pub name: &'static str,
    pub value_register: &'static str,
    pub base_register: &'static str,
    pub index_register: &'static str,
    /// Immediate stack/local origin of the source base register before the load.
    ///
    /// As with store destinations, this is decompiler evidence for later
    /// descriptor aliasing, not a final onsite-RI/BO chemistry label.
    pub base_origin: &'static str,
    /// Immediate arithmetic origin of the source index register before the load.
    pub index_origin: &'static str,
    pub evidence_lines: &'static [usize],
}

/// Store destination recovered from the x64 `get_gons` worker ASM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbGetGonsStoreDestination {
    pub name: &'static str,
    pub value_register: &'static str,
    pub base_register: &'static str,
    pub index_register: &'static str,
    /// Immediate stack/local origin of the base register before the store.
    ///
    /// This is a decompiler audit aid for assigning SI Eq. 154-156 source
    /// fields to the final onsite-RI/BO descriptors. It deliberately remains a
    /// register-level origin, not a chemical descriptor label.
    pub base_origin: &'static str,
    /// Immediate arithmetic origin of the index register before the store.
    pub index_origin: &'static str,
    pub evidence_lines: &'static [usize],
}

const GXTB_GET_GONS_OUTPUT_DESCRIPTORS: [&str; 4] = ["arg_10h", "arg_18h", "arg_20h", "arg_28h"];

const GXTB_GET_GONS_WORKER_POINTER_BINDINGS: [GxtbGetGonsWorkerPointerBinding; 4] = [
    GxtbGetGonsWorkerPointerBinding {
        descriptor: "arg_10h",
        local: "piVar4",
        pointer_type: "int32_t **",
    },
    GxtbGetGonsWorkerPointerBinding {
        descriptor: "arg_18h",
        local: "puVar51",
        pointer_type: "uint64_t **",
    },
    GxtbGetGonsWorkerPointerBinding {
        descriptor: "arg_20h",
        local: "piVar11",
        pointer_type: "int64_t **",
    },
    GxtbGetGonsWorkerPointerBinding {
        descriptor: "arg_28h",
        local: "piVar52",
        pointer_type: "int64_t **",
    },
];

const GXTB_GET_GONS_SCALAR_CONSTANTS: [GxtbGetGonsScalarConstant; 2] = [
    GxtbGetGonsScalarConstant {
        hex: "0x3fe0000000000000",
        value: 0.5,
        label: "positive half",
    },
    GxtbGetGonsScalarConstant {
        hex: "0xbfe0000000000000",
        value: -0.5,
        label: "negative half",
    },
];

const GXTB_GET_GONS_WRAPPER_CONTRACT: GxtbGetGonsWrapperContract = GxtbGetGonsWrapperContract {
    worker: "fcn.0804d862",
    output_descriptors: &GXTB_GET_GONS_OUTPUT_DESCRIPTORS,
    zeroed_descriptors: &GXTB_GET_GONS_OUTPUT_DESCRIPTORS,
    worker_pointer_bindings: &GXTB_GET_GONS_WORKER_POINTER_BINDINGS,
    scalar_constants: &GXTB_GET_GONS_SCALAR_CONSTANTS,
};

const GXTB_GET_GONS_SOURCE_LOADS: [GxtbGetGonsSourceLoad; 3] = [
    GxtbGetGonsSourceLoad {
        name: "lhs_source",
        value_register: "xmm13",
        base_register: "rdx",
        index_register: "rsi",
        base_origin: "var_38h",
        index_origin: "var_90h * rax",
        evidence_lines: &[562],
    },
    GxtbGetGonsSourceLoad {
        name: "rhs_source",
        value_register: "xmm19",
        base_register: "rdi",
        index_register: "r8",
        base_origin: "var_c0h",
        index_origin: "var_98h * rax",
        evidence_lines: &[563],
    },
    GxtbGetGonsSourceLoad {
        name: "auxiliary_source",
        value_register: "xmm16",
        base_register: "r11",
        index_register: "r12",
        base_origin: "var_b8h",
        index_origin: "(r9 + r10) * rax",
        evidence_lines: &[573],
    },
];

const GXTB_GET_GONS_STORE_DESTINATIONS: [GxtbGetGonsStoreDestination; 4] = [
    GxtbGetGonsStoreDestination {
        name: "scaled_auxiliary_complement",
        value_register: "xmm19",
        base_register: "r15",
        index_register: "rdx",
        base_origin: "var_a8h",
        index_origin: "(r13 + r14) * rax",
        evidence_lines: &[582],
    },
    GxtbGetGonsStoreDestination {
        name: "negative_scaled_lhs_auxiliary",
        value_register: "xmm15",
        base_register: "r8",
        index_register: "r9",
        base_origin: "var_f8h",
        index_origin: "((rsi + rdi) + var_70h) * rax",
        evidence_lines: &[583],
    },
    GxtbGetGonsStoreDestination {
        name: "normalized_scaled_auxiliary_complement",
        value_register: "xmm16",
        base_register: "rsi",
        index_register: "rdi",
        base_origin: "var_a0h",
        index_origin: "rax * var_108h",
        evidence_lines: &[597],
    },
    GxtbGetGonsStoreDestination {
        name: "normalized_negative_scaled_lhs_auxiliary",
        value_register: "xmm15",
        base_register: "rax",
        index_register: "r10",
        base_origin: "var_118h",
        index_origin: "(r8 + r9) * rax",
        evidence_lines: &[601],
    },
];

const GXTB_GET_GONS_SEMANTIC_OPERATIONS: [GxtbGetGonsSemanticOperation; 9] = [
    GxtbGetGonsSemanticOperation {
        name: "positive_half_scale",
        rust_expression: "let positive_half_scale = 0.5 * scale;",
        evidence_lines: &[201],
    },
    GxtbGetGonsSemanticOperation {
        name: "negative_half_scale",
        rust_expression: "let negative_half_scale = -0.5 * scale;",
        evidence_lines: &[203],
    },
    GxtbGetGonsSemanticOperation {
        name: "lhs_times_positive_half",
        rust_expression:
            "lhs_times_positive_half[(row, col)] = lhs[(row, col)] * positive_half_scale;",
        evidence_lines: &[316, 348],
    },
    GxtbGetGonsSemanticOperation {
        name: "lhs_times_rhs",
        rust_expression: "lhs_times_rhs[(row, col)] = lhs[(row, col)] * rhs[(row, col)];",
        evidence_lines: &[319, 345],
    },
    GxtbGetGonsSemanticOperation {
        name: "scaled_auxiliary_complement",
        rust_expression: "scaled_auxiliary_complement[(row, col)] = (-scaled_auxiliary).mul_add(lhs_times_rhs[(row, col)], scaled_auxiliary);",
        evidence_lines: &[563, 573, 577, 579, 582],
    },
    GxtbGetGonsSemanticOperation {
        name: "negative_scaled_lhs_auxiliary",
        rust_expression: "negative_scaled_lhs_auxiliary[(row, col)] = -2.0 * (lhs_times_positive_half[(row, col)] * auxiliary[(row, col)]);",
        evidence_lines: &[564, 573, 576, 578, 580, 583],
    },
    GxtbGetGonsSemanticOperation {
        name: "angular_normalization",
        rust_expression:
            "let angular_normalization = 1.0 / (4.0 * angular_momentum as Real + 2.0);",
        evidence_lines: &[587, 588, 589],
    },
    GxtbGetGonsSemanticOperation {
        name: "normalized_scaled_auxiliary_complement",
        rust_expression: "normalized_scaled_auxiliary_complement[(row, col)] = scaled_auxiliary_complement[(row, col)] * angular_normalization;",
        evidence_lines: &[595, 597],
    },
    GxtbGetGonsSemanticOperation {
        name: "normalized_negative_scaled_lhs_auxiliary",
        rust_expression: "normalized_negative_scaled_lhs_auxiliary[(row, col)] = negative_scaled_lhs_auxiliary[(row, col)] * angular_normalization;",
        evidence_lines: &[596, 601],
    },
];

/// Reviewed x64 `get_gons` semantic operations from the generated slice report.
///
/// This mirrors
/// `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.json`
/// `get_gons.worker_semantic_operations`. Keeping the expressions and evidence
/// lines in production tests ties the safe Rust source-product helper to the
/// decompile -> semantic slice -> production-port pipeline without carrying raw
/// generated C into the crate.
pub fn gxtb_get_gons_semantic_operations() -> &'static [GxtbGetGonsSemanticOperation] {
    &GXTB_GET_GONS_SEMANTIC_OPERATIONS
}

/// Reviewed x64 wrapper contract for `get_gons`.
///
/// This mirrors
/// `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.json`
/// `get_gons`: the wrapper zeroes `arg_10h`, `arg_18h`, `arg_20h`, and
/// `arg_28h`, then calls `fcn.0804d862` with those four descriptors bound to
/// the recovered local pointer variables. The descriptor-to-chemistry mapping
/// remains intentionally unresolved; this API records only the reviewed
/// decompile contract that future safe Rust source-field wiring must preserve.
pub fn gxtb_get_gons_wrapper_contract() -> &'static GxtbGetGonsWrapperContract {
    &GXTB_GET_GONS_WRAPPER_CONTRACT
}

/// Reviewed x64 source loads for the first recovered `get_gons` ASM block.
///
/// These are the three memory operands feeding the scalar sequence that later
/// stores `scaled_auxiliary_complement` and
/// `negative_scaled_lhs_auxiliary`. The names match the safe Rust source-field
/// helper inputs and remain register-origin metadata until the wrapper output
/// descriptors are assigned to final BO/onsite-RI chemistry.
pub fn gxtb_get_gons_source_loads() -> &'static [GxtbGetGonsSourceLoad] {
    &GXTB_GET_GONS_SOURCE_LOADS
}

/// Reviewed x64 store destinations for the first recovered `get_gons` ASM block.
///
/// These records are intentionally register-level. They connect the safe Rust
/// source arrays in [`gxtb_get_gons_completed_source_fields`] to the ASM store
/// instructions, but they do not assign the four stores to BO/onsite-RI
/// chemistry descriptors yet. That final mapping depends on unresolved Fortran
/// descriptor aliases around the wrapper output arguments.
pub fn gxtb_get_gons_store_destinations() -> &'static [GxtbGetGonsStoreDestination] {
    &GXTB_GET_GONS_STORE_DESTINATIONS
}

/// Angular post-normalization recovered from the closed x64 `get_gons` worker.
///
/// The assembly branch after the first source-product stores tests the local
/// angular momentum and jumps over this division for `l=0`. For `l>0`, it
/// evaluates `1/(4*l + 2)` before writing the additional normalized source
/// descriptors. The destination meaning is still decompile-gated, so this
/// helper exposes only the verified scalar factor.
pub fn gxtb_get_gons_angular_normalization(angular_momentum: usize) -> Option<Real> {
    (angular_momentum > 0).then_some(1.0 / (4.0 * angular_momentum as Real + 2.0))
}

pub fn gxtb_get_gons_source_products(
    lhs: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
    scale: Real,
) -> Result<GxtbGetGonsSourceProducts> {
    if lhs.dim() != rhs.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons source products need same-shaped matrices, got {:?} and {:?}",
            lhs.dim(),
            rhs.dim()
        )));
    }
    if !scale.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons source scale must be finite, got {scale}"
        )));
    }

    let positive_half_scale = 0.5 * scale;
    let negative_half_scale = -0.5 * scale;
    if !positive_half_scale.is_finite() || !negative_half_scale.is_finite() {
        return Err(Error::Numerical(format!(
            "g-xTB get_gons half-scales are invalid: +{} -{}",
            positive_half_scale, negative_half_scale
        )));
    }

    let mut lhs_times_positive_half = Array2::zeros(lhs.dim());
    let mut lhs_times_rhs = Array2::zeros(lhs.dim());
    for (((row, col), &lhs_value), &rhs_value) in lhs.indexed_iter().zip(rhs.iter()) {
        if !lhs_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_gons lhs({row},{col}) must be finite, got {lhs_value}"
            )));
        }
        if !rhs_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_gons rhs({row},{col}) must be finite, got {rhs_value}"
            )));
        }
        let scaled_lhs = lhs_value * positive_half_scale;
        let product = lhs_value * rhs_value;
        if !scaled_lhs.is_finite() || !product.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_gons source product({row},{col}) is invalid: scaled={scaled_lhs} product={product}"
            )));
        }
        lhs_times_positive_half[[row, col]] = scaled_lhs;
        lhs_times_rhs[[row, col]] = product;
    }

    Ok(GxtbGetGonsSourceProducts {
        positive_half_scale,
        negative_half_scale,
        lhs_times_positive_half,
        lhs_times_rhs,
    })
}

pub fn gxtb_get_gons_completed_source_fields(
    lhs: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
    auxiliary: ArrayView2<'_, Real>,
    angular_momentum: usize,
    scale: Real,
) -> Result<GxtbGetGonsCompletedSourceFields> {
    if lhs.dim() != auxiliary.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons completed fields need same-shaped lhs/auxiliary matrices, got {:?} and {:?}",
            lhs.dim(),
            auxiliary.dim()
        )));
    }

    let source_products = gxtb_get_gons_source_products(lhs, rhs, scale)?;
    let mut scaled_auxiliary_complement = Array2::zeros(lhs.dim());
    let mut negative_scaled_lhs_auxiliary = Array2::zeros(lhs.dim());

    for ((row, col), &auxiliary_value) in auxiliary.indexed_iter() {
        if !auxiliary_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_gons auxiliary({row},{col}) must be finite, got {auxiliary_value}"
            )));
        }

        let scaled_auxiliary = scale * auxiliary_value;
        // vfnmadd213sd xmm19,xmm14,xmm14:
        // destination = -(scaled_auxiliary * lhs_times_rhs) + scaled_auxiliary.
        let complement = (-scaled_auxiliary)
            .mul_add(source_products.lhs_times_rhs[[row, col]], scaled_auxiliary);
        let negative =
            -2.0 * (source_products.lhs_times_positive_half[[row, col]] * auxiliary_value);
        if !scaled_auxiliary.is_finite() || !complement.is_finite() || !negative.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_gons completed field({row},{col}) is invalid: scaled_auxiliary={scaled_auxiliary} complement={complement} negative={negative}"
            )));
        }

        scaled_auxiliary_complement[[row, col]] = complement;
        negative_scaled_lhs_auxiliary[[row, col]] = negative;
    }

    let angular_normalization = gxtb_get_gons_angular_normalization(angular_momentum);
    let (normalized_scaled_auxiliary_complement, normalized_negative_scaled_lhs_auxiliary) =
        if let Some(normalization) = angular_normalization {
            let mut normalized_complement = Array2::zeros(lhs.dim());
            let mut normalized_negative = Array2::zeros(lhs.dim());
            for ((row, col), &complement) in scaled_auxiliary_complement.indexed_iter() {
                let normalized_complement_value = complement * normalization;
                let normalized_negative_value =
                    negative_scaled_lhs_auxiliary[[row, col]] * normalization;
                if !normalized_complement_value.is_finite()
                    || !normalized_negative_value.is_finite()
                {
                    return Err(Error::Numerical(format!(
                        "g-xTB get_gons normalized field({row},{col}) is invalid: \
                         complement={normalized_complement_value} negative={normalized_negative_value}"
                    )));
                }
                normalized_complement[[row, col]] = normalized_complement_value;
                normalized_negative[[row, col]] = normalized_negative_value;
            }
            (Some(normalized_complement), Some(normalized_negative))
        } else {
            (None, None)
        };

    Ok(GxtbGetGonsCompletedSourceFields {
        source_products,
        scaled_auxiliary_complement,
        negative_scaled_lhs_auxiliary,
        normalized_scaled_auxiliary_complement,
        normalized_negative_scaled_lhs_auxiliary,
    })
}

/// Write the recovered finite `get_gons` source fields into explicit outputs.
///
/// The x64 worker stores the two unnormalized fields for all angular momenta
/// and stores the two normalized fields only on the `l > 0` branch. This helper
/// ports only that safe write boundary. Callers still own descriptor aliasing
/// to final BO/onsite-RI chemistry and must zero any wrapper outputs before
/// calling, matching the recovered `get_gons` wrapper contract.
pub fn gxtb_get_gons_write_completed_source_fields(
    fields: &GxtbGetGonsCompletedSourceFields,
    mut outputs: GxtbGetGonsOutputViewsMut<'_>,
) -> Result<()> {
    let shape = validate_gons_completed_field_shapes(fields)?;

    validate_gons_output_shape(
        "scaled_auxiliary_complement",
        outputs.scaled_auxiliary_complement.dim(),
        shape,
    )?;
    validate_gons_output_shape(
        "negative_scaled_lhs_auxiliary",
        outputs.negative_scaled_lhs_auxiliary.dim(),
        shape,
    )?;

    outputs
        .scaled_auxiliary_complement
        .assign(&fields.scaled_auxiliary_complement);
    outputs
        .negative_scaled_lhs_auxiliary
        .assign(&fields.negative_scaled_lhs_auxiliary);

    match (
        fields.normalized_scaled_auxiliary_complement.as_ref(),
        outputs.normalized_scaled_auxiliary_complement.as_mut(),
    ) {
        (Some(source), Some(target)) => {
            validate_gons_output_shape(
                "normalized_scaled_auxiliary_complement",
                target.dim(),
                shape,
            )?;
            target.assign(source);
        }
        (Some(_), None) => {
            return Err(Error::InvalidInput(
                "g-xTB get_gons l>0 normalized_scaled_auxiliary_complement output is missing"
                    .to_string(),
            ));
        }
        (None, _) => {}
    }

    match (
        fields.normalized_negative_scaled_lhs_auxiliary.as_ref(),
        outputs.normalized_negative_scaled_lhs_auxiliary.as_mut(),
    ) {
        (Some(source), Some(target)) => {
            validate_gons_output_shape(
                "normalized_negative_scaled_lhs_auxiliary",
                target.dim(),
                shape,
            )?;
            target.assign(source);
        }
        (Some(_), None) => {
            return Err(Error::InvalidInput(
                "g-xTB get_gons l>0 normalized_negative_scaled_lhs_auxiliary output is missing"
                    .to_string(),
            ));
        }
        (None, _) => {}
    }

    Ok(())
}

/// Zero the recovered `get_gons` outputs and apply the reviewed store block.
///
/// The decompiled wrapper zeroes all four output descriptors before calling the
/// worker. This helper combines that wrapper behavior with
/// [`gxtb_get_gons_write_completed_source_fields`], so the `l=0` normalized
/// outputs remain zero when the worker skips their stores.
pub fn gxtb_get_gons_zero_and_write_completed_source_fields(
    fields: &GxtbGetGonsCompletedSourceFields,
    mut outputs: GxtbGetGonsOutputViewsMut<'_>,
) -> Result<()> {
    let shape = validate_gons_completed_field_shapes(fields)?;
    validate_gons_output_shape(
        "scaled_auxiliary_complement",
        outputs.scaled_auxiliary_complement.dim(),
        shape,
    )?;
    validate_gons_output_shape(
        "negative_scaled_lhs_auxiliary",
        outputs.negative_scaled_lhs_auxiliary.dim(),
        shape,
    )?;
    if let Some(target) = outputs.normalized_scaled_auxiliary_complement.as_ref() {
        validate_gons_output_shape(
            "normalized_scaled_auxiliary_complement",
            target.dim(),
            shape,
        )?;
    }
    if let Some(target) = outputs.normalized_negative_scaled_lhs_auxiliary.as_ref() {
        validate_gons_output_shape(
            "normalized_negative_scaled_lhs_auxiliary",
            target.dim(),
            shape,
        )?;
    }
    if fields.normalized_scaled_auxiliary_complement.is_some()
        && outputs.normalized_scaled_auxiliary_complement.is_none()
    {
        return Err(Error::InvalidInput(
            "g-xTB get_gons l>0 normalized_scaled_auxiliary_complement output is missing"
                .to_string(),
        ));
    }
    if fields.normalized_negative_scaled_lhs_auxiliary.is_some()
        && outputs.normalized_negative_scaled_lhs_auxiliary.is_none()
    {
        return Err(Error::InvalidInput(
            "g-xTB get_gons l>0 normalized_negative_scaled_lhs_auxiliary output is missing"
                .to_string(),
        ));
    }

    outputs.scaled_auxiliary_complement.fill(0.0);
    outputs.negative_scaled_lhs_auxiliary.fill(0.0);
    if let Some(target) = outputs.normalized_scaled_auxiliary_complement.as_mut() {
        target.fill(0.0);
    }
    if let Some(target) = outputs.normalized_negative_scaled_lhs_auxiliary.as_mut() {
        target.fill(0.0);
    }

    gxtb_get_gons_write_completed_source_fields(fields, outputs)
}

fn validate_gons_completed_field_shapes(
    fields: &GxtbGetGonsCompletedSourceFields,
) -> Result<(usize, usize)> {
    let shape = fields.scaled_auxiliary_complement.dim();
    if fields.negative_scaled_lhs_auxiliary.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons completed fields need matching source shapes, got {:?} and {:?}",
            shape,
            fields.negative_scaled_lhs_auxiliary.dim()
        )));
    }
    if let Some(source) = fields.normalized_scaled_auxiliary_complement.as_ref() {
        if source.dim() != shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_gons normalized_scaled_auxiliary_complement source needs shape {:?}, got {:?}",
                shape,
                source.dim()
            )));
        }
    }
    if let Some(source) = fields.normalized_negative_scaled_lhs_auxiliary.as_ref() {
        if source.dim() != shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_gons normalized_negative_scaled_lhs_auxiliary source needs shape {:?}, got {:?}",
                shape,
                source.dim()
            )));
        }
    }
    Ok(shape)
}

fn validate_gons_output_shape(
    label: &str,
    actual: (usize, usize),
    expected: (usize, usize),
) -> Result<()> {
    if actual != expected {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons {label} output needs shape {:?}, got {:?}",
            expected, actual
        )));
    }
    Ok(())
}

/// Safe Rust source-field port of the closed g-xTB `wrap_daxpy` call.
///
/// The x64 finite `get_kfock` source setup calls
/// `tblite_blas_level1_mp_wrap_daxpy_` before the final source-field BLAS
/// products. This keeps the BLAS level-1 primitive explicit as
/// `Y := alpha * X + Y`, without relying on external BLAS.
pub fn gxtb_source_field_daxpy(
    xvec: ArrayView1<'_, Real>,
    yvec: ArrayView1<'_, Real>,
    alpha: Real,
) -> Result<Array1<Real>> {
    if xvec.len() != yvec.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field daxpy needs same-length vectors, got X={} Y={}",
            xvec.len(),
            yvec.len()
        )));
    }
    if !alpha.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field daxpy needs finite alpha, got {alpha}"
        )));
    }

    let mut out = Array1::zeros(xvec.len());
    for (index, (&x_value, &y_value)) in xvec.iter().zip(yvec.iter()).enumerate() {
        if !x_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field daxpy X({index}) must be finite, got {x_value}"
            )));
        }
        if !y_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field daxpy Y({index}) must be finite, got {y_value}"
            )));
        }
        let value = alpha * x_value + y_value;
        if !value.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock source-field daxpy result({index}) is invalid: {value}"
            )));
        }
        out[index] = value;
    }

    Ok(out)
}

/// Apply the recovered `get_kfock` column-scaled DAXPY source-field pattern.
///
/// The reviewed x64 setup around lines 3211 and 3283 loads one scalar per
/// column from a source vector (`iStack_520` or `iStack_580`), multiplies it by
/// a closed literal (`0.25` or `0.5`), then calls `wrap_daxpy` on the current
/// source/destination vector descriptor. This helper ports that matrix-level
/// pattern as `target[:,j] += prefactor * column_scales[j] * source[:,j]`.
pub fn gxtb_source_field_scaled_column_daxpy(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    column_scales: ArrayView1<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    if target.dim() != source.dim() || column_scales.len() != source.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock column-scaled daxpy needs matching source/target matrices and one scale per column, got target={:?} source={:?} scales={}",
            target.dim(),
            source.dim(),
            column_scales.len()
        )));
    }
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock column-scaled daxpy needs finite prefactor, got {prefactor}"
        )));
    }

    for column in 0..source.ncols() {
        let scale = column_scales[column];
        if !scale.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock column-scaled daxpy scale({column}) must be finite, got {scale}"
            )));
        }
        let alpha = prefactor * scale;
        if !alpha.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock column-scaled daxpy alpha({column}) is invalid: {alpha}"
            )));
        }
        let current = target.column(column).to_owned();
        let updated = gxtb_source_field_daxpy(source.column(column), current.view(), alpha)?;
        target.column_mut(column).assign(&updated);
    }

    Ok(())
}

/// Apply the two reviewed finite `get_kfock` DAXPY setup updates.
///
/// Line 3211 uses the `0.25` literal with scales loaded from `iStack_520`.
/// Line 3283 uses the `0.5` literal with scales loaded from `iStack_580`.
/// The descriptor-to-chemistry mapping is still explicit at the call site; this
/// helper only fixes the recovered source-field arithmetic.
pub fn gxtb_get_kfock_apply_recovered_daxpy_updates(
    target_025: &mut Array2<Real>,
    source_025: ArrayView2<'_, Real>,
    i_stack_520_scales: ArrayView1<'_, Real>,
    target_05: &mut Array2<Real>,
    source_05: ArrayView2<'_, Real>,
    i_stack_580_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    gxtb_source_field_scaled_column_daxpy(target_025, source_025, i_stack_520_scales, 0.25)?;
    gxtb_source_field_scaled_column_daxpy(target_05, source_05, i_stack_580_scales, 0.5)?;

    Ok(())
}

/// Apply the recovered x64 line-3211 DAXPY update from `var_4a0h`.
///
/// The finite `get_kfock` decompile loads one scale per column from
/// `iStack_520`, multiplies it by the literal `0.25`, and calls `wrap_daxpy`
/// with a `var_4a0h` source descriptor and `var_760h` destination column. This
/// wrapper names that exact recovered source-field update while leaving the
/// final BO/onsite-RI chemistry label explicit.
pub fn gxtb_get_kfock_apply_var4a0_line3211_daxpy_update(
    var_760: &mut Array2<Real>,
    var_4a0: ArrayView2<'_, Real>,
    i_stack_520_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    gxtb_source_field_scaled_column_daxpy(var_760, var_4a0, i_stack_520_scales, 0.25)
}

/// Apply the recovered x64 line-3283 DAXPY update from `var_4a0h`.
///
/// After the late `var_4a0h` DSYMM/DGEMM segment, finite `get_kfock` builds an
/// `iStack_628` destination descriptor, loads one scale per column from
/// `iStack_580`, multiplies it by the literal `0.5`, and calls `wrap_daxpy`
/// with an `iStack_670` descriptor rooted at `var_4a0h`. The following
/// `iStack_5e0` scalar scatter remains a separate recovered operation.
pub fn gxtb_get_kfock_apply_var4a0_line3283_daxpy_update(
    i_stack_628: &mut Array2<Real>,
    var_4a0: ArrayView2<'_, Real>,
    i_stack_580_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    gxtb_source_field_scaled_column_daxpy(i_stack_628, var_4a0, i_stack_580_scales, 0.5)
}

/// Apply the recovered line-3283 DAXPY and scalar scatter sequence.
///
/// The x64 branch first updates `iStack_628` from the `var_4a0h`-rooted
/// `iStack_670` descriptor with the `0.5 * iStack_580[j]` DAXPY scale, then
/// immediately performs the explicit-index `0.25 * iStack_5e0` scalar scatter
/// into the caller's target descriptor. Descriptor-index arithmetic remains
/// caller-owned until the surrounding `iStack_d0` layout is fully labeled.
pub fn gxtb_get_kfock_apply_var4a0_line3283_daxpy_and_scatter(
    i_stack_628: &mut Array2<Real>,
    var_4a0: ArrayView2<'_, Real>,
    i_stack_580_scales: ArrayView1<'_, Real>,
    scatter_target: ArrayViewMut1<'_, Real>,
    i_stack_5e0: ArrayView1<'_, Real>,
    target_indices: &[usize],
) -> Result<()> {
    gxtb_get_kfock_apply_var4a0_line3283_daxpy_update(i_stack_628, var_4a0, i_stack_580_scales)?;
    gxtb_get_kfock_apply_recovered_quarter_scatter_add(scatter_target, i_stack_5e0, target_indices)
}

/// Build the recovered `iStack_800` source vector from the current `var_4a8` column.
///
/// The finite x64 `get_kfock` branch stores `var_798h._4_4_` as a one-based
/// loop index, computes the descriptor base `(index - lower_bound) * stride`
/// at lines 1458 and 1470, copies that current `var_4a8` column into
/// `iStack_800` at lines 1487-1495 plus the scalar tail at lines 1510-1512,
/// and then passes `&iStack_800` to the line-1529 `onsite_fx_symv` call. This
/// helper ports only that clear producer. The later `iStack_860` and
/// `iStack_8c0` scratch producers remain explicit until their descriptor
/// lower-bound arithmetic is fully assigned.
pub fn gxtb_get_kfock_var4a8_current_column_source(
    var_4a8: ArrayView2<'_, Real>,
    one_based_column: usize,
) -> Result<Array1<Real>> {
    if one_based_column == 0 || one_based_column > var_4a8.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock var_4a8 current column index must be in 1..={}, got {one_based_column}",
            var_4a8.ncols()
        )));
    }

    let column = one_based_column - 1;
    let mut source = Array1::zeros(var_4a8.nrows());
    for row in 0..var_4a8.nrows() {
        let value = var_4a8[[row, column]];
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock var_4a8 current-column source ({row},{column}) must be finite, got {value}"
            )));
        }
        source[row] = value;
    }

    Ok(source)
}

/// Build the recovered `iStack_860` source vector from the `var_760` diagonal.
///
/// After the line-1529 `onsite_fx_symv` call, x64 `get_kfock` copies
/// `var_760` into `iStack_860` at lines 1543-1550 and 1564-1566 before the
/// line-1582 `onsite_fx_symv` call. The descriptor state is explicit in the
/// same function: `var_708 = 1`, `var_720 = 1`, row stride is `8`, and column
/// stride is `var_710`. Substituting those bounds into the recovered address
/// formula selects `var_760[k,k]`. This helper ports only that diagonal
/// producer; it does not assign the later BO/onsite-RI chemistry labels.
pub fn gxtb_get_kfock_var760_diagonal_source(
    var_760: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    if var_760.nrows() != var_760.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock var_760 diagonal source needs a square matrix, got {:?}",
            var_760.dim()
        )));
    }

    let mut source = Array1::zeros(var_760.nrows());
    for index in 0..var_760.nrows() {
        let value = var_760[[index, index]];
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock var_760 diagonal source ({index},{index}) must be finite, got {value}"
            )));
        }
        source[index] = value;
    }

    Ok(source)
}

/// Build the recovered `iStack_8c0` source vector from `iStack_920` row sums.
///
/// The x64 finite `get_kfock` branch zeroes the temporary `puVar29` scratch
/// vector at lines 2274-2297, accumulates row pairs plus an optional tail from
/// `iStack_920` into it at lines 2324-2460, copies that vector to `iStack_8c0`
/// at lines 2474-2490, and passes `&iStack_8c0` to the line-2505
/// `onsite_fx_symv` call. The vectorized pair loop is a column-wise row
/// reduction, so this safe Rust helper exposes the semantic source as
/// `source[col] = sum_row iStack_920[row,col]`. The upstream construction of
/// `iStack_920` and final BO/onsite-RI labels remain caller-owned.
pub fn gxtb_get_kfock_istack920_row_sum_source(
    i_stack_920: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    let mut source: Array1<Real> = Array1::zeros(i_stack_920.ncols());
    for row in 0..i_stack_920.nrows() {
        for column in 0..i_stack_920.ncols() {
            let value = i_stack_920[[row, column]];
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB get_kfock iStack_920 row-sum source ({row},{column}) must be finite, got {value}"
                )));
            }
            let updated = source[column] + value;
            if !updated.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB get_kfock iStack_920 row-sum source column {column} overflowed to {updated}"
                )));
            }
            source[column] = updated;
        }
    }

    Ok(source)
}

/// Apply the recovered x64 `get_kfock` line-3283 scalar scatter update.
///
/// Immediately after the second recovered DAXPY loop, the decompile loads one
/// scalar from `iStack_5e0`, loads an existing target scalar through the
/// descriptor-index arithmetic around `iStack_d0`, and stores
/// `old + 0.25 * iStack_5e0[k]` using `vfmadd213sd`. The descriptor arithmetic
/// is still caller-owned; this helper ports only the safe explicit-index
/// scatter-add and keeps the recovered `0.25` literal named.
pub fn gxtb_get_kfock_apply_recovered_quarter_scatter_add(
    mut target: ArrayViewMut1<'_, Real>,
    i_stack_5e0: ArrayView1<'_, Real>,
    target_indices: &[usize],
) -> Result<()> {
    if i_stack_5e0.len() != target_indices.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock line-3283 scatter add needs one target index per iStack_5e0 scalar, got {} values and {} indices",
            i_stack_5e0.len(),
            target_indices.len()
        )));
    }

    for (slot, (&source_value, &target_index)) in
        i_stack_5e0.iter().zip(target_indices.iter()).enumerate()
    {
        if target_index >= target.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3283 scatter target index {target_index} for slot {slot} is out of bounds for length {}",
                target.len()
            )));
        }
        if !source_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3283 iStack_5e0 scalar {slot} must be finite, got {source_value}"
            )));
        }
        let previous = target[target_index];
        if !previous.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3283 target scalar {target_index} must start finite, got {previous}"
            )));
        }
        let updated = source_value.mul_add(GXTB_KFOCK_LINE_3283_SCATTER_PREFACTOR, previous);
        if !updated.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock line-3283 scatter result for slot {slot} is invalid: {updated}"
            )));
        }
        target[target_index] = updated;
    }

    Ok(())
}

/// Descriptor fields for the recovered x64 `get_kfock` line-3297 scatter index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockLine3297ScatterIndexInput {
    /// Length of the flattened target buffer addressed by the recovered store.
    pub target_len: usize,
    /// Number of loop slots to translate into target indices.
    pub slot_count: usize,
    /// Outer descriptor index loaded as `var_798h._4_4_`.
    pub outer_index: isize,
    /// Outer descriptor lower bound loaded from `iStack_d0 + 0x420`.
    pub outer_lower_bound: isize,
    /// Element-normalized outer stride corresponding to `iStack_d0 + 0x418`.
    pub outer_stride: isize,
    /// Column descriptor lower bound loaded from `iStack_d0 + 0x408`.
    pub column_lower_bound: isize,
    /// Element-normalized column stride corresponding to `iStack_d0 + 0x400`.
    pub column_stride: isize,
    /// Diagonal descriptor lower bound loaded from `iStack_d0 + 0x3f0`.
    pub diagonal_lower_bound: isize,
}

/// Translate the recovered x64 line-3297 scatter descriptor arithmetic.
///
/// Lines 3286-3297 compute `iVar46` from the current loop slot, increment the
/// loop slot for the column descriptor, then read/write
/// `base + byte_outer_stride*(outer-lower) + byte_column_stride*(slot+1-lower)
/// + 8 + 8*(slot-diagonal_lower)`. This helper takes the two byte strides after
/// division by `sizeof(Real)` and returns element indices relative to the target
/// base so the caller can feed them to
/// [`gxtb_get_kfock_apply_recovered_quarter_scatter_add`].
pub fn gxtb_get_kfock_line_3297_scatter_indices(
    input: GxtbKfockLine3297ScatterIndexInput,
) -> Result<Vec<usize>> {
    let outer_delta = input
        .outer_index
        .checked_sub(input.outer_lower_bound)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 outer index overflow: {} - {}",
                input.outer_index, input.outer_lower_bound
            ))
        })?;
    let outer_offset = outer_delta.checked_mul(input.outer_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock line-3297 outer offset overflow: {outer_delta} * {}",
            input.outer_stride
        ))
    })?;

    let mut indices = Vec::with_capacity(input.slot_count);
    for slot in 0..input.slot_count {
        let slot_index = isize::try_from(slot).map_err(|_| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 slot {slot} exceeds isize range"
            ))
        })?;
        let incremented_slot = slot_index.checked_add(1).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 incremented slot overflows for slot {slot}"
            ))
        })?;
        let column_delta = incremented_slot
            .checked_sub(input.column_lower_bound)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 column index overflow: {incremented_slot} - {}",
                    input.column_lower_bound
                ))
            })?;
        let column_offset = column_delta
            .checked_mul(input.column_stride)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 column offset overflow: {column_delta} * {}",
                    input.column_stride
                ))
            })?;
        let diagonal_offset = slot_index
            .checked_sub(input.diagonal_lower_bound)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 diagonal index overflow: {slot_index} - {}",
                    input.diagonal_lower_bound
                ))
            })?;
        let descriptor_index = outer_offset
            .checked_add(column_offset)
            .and_then(|value| value.checked_add(1))
            .and_then(|value| value.checked_add(diagonal_offset))
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 target index overflow for slot {slot}"
                ))
            })?;
        if descriptor_index < 0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 target index {descriptor_index} for slot {slot} is negative"
            )));
        }
        let target_index = usize::try_from(descriptor_index).map_err(|_| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 target index {descriptor_index} for slot {slot} exceeds usize range"
            ))
        })?;
        if target_index >= input.target_len {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 target index {target_index} for slot {slot} is out of bounds for length {}",
                input.target_len
            )));
        }
        indices.push(target_index);
    }

    Ok(indices)
}

/// Apply the decompiled `onsite_fx_symv` source setup to every matrix column.
///
/// The x64 `get_kfock` source setup copies current AO slices into temporary
/// descriptors such as `iStack_800`, `iStack_860`, and `iStack_8c0`, calls the
/// recovered `onsite_fx_symv` worker, then stores the output vectors in sibling
/// descriptors (`iStack_520`, `iStack_580`, `iStack_5e0`). This helper is the
/// safe matrix-level adapter around the already-ported vector worker.
pub fn gxtb_source_field_onsite_fx_symv_columns(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<()> {
    if target.dim() != source.dim() || source.nrows() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock onsite-FX source setup needs source/target matrices with {} AO rows and matching shape, got target={:?} source={:?}",
            basis.nao,
            target.dim(),
            source.dim()
        )));
    }

    for column in 0..source.ncols() {
        let source_column = source.column(column).to_vec();
        let mut target_column = target.column(column).to_vec();
        gxtb_onsite_fx_tensor_symv(&mut target_column, &source_column, basis, tensor)?;
        for (row, value) in target_column.into_iter().enumerate() {
            target[[row, column]] = value;
        }
    }

    Ok(())
}

/// Recovered onsite-FX source descriptors before the finite `get_kfock` clusters.
///
/// The x64 setup calls `onsite_fx_symv` three times, with descriptor pairs
/// `iStack_800 -> iStack_520`, `iStack_860 -> iStack_580`, and
/// `iStack_8c0 -> iStack_5e0`. These names deliberately remain recovered stack
/// labels until the surrounding source formulas are fully mapped.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockOnsiteFxSourceFields {
    pub i_stack_520: Array2<Real>,
    pub i_stack_580: Array2<Real>,
    pub i_stack_5e0: Array2<Real>,
}

/// Recovered single-column onsite-FX source vectors before the finite clusters.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockOnsiteFxSourceVectors {
    pub i_stack_520: Array1<Real>,
    pub i_stack_580: Array1<Real>,
    pub i_stack_5e0: Array1<Real>,
}

/// Recovered single-column inputs to the three onsite-FX source-vector calls.
///
/// These are also the first four fan-in descriptors named by the x64 line-2541
/// outlined worker metadata, after `var_760h`: `iStack_800`, `iStack_860`, and
/// `iStack_8c0`. Keeping them explicit avoids recomputing descriptor sources
/// when the worker body is wired.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockOnsiteFxInputVectors {
    pub i_stack_800: Array1<Real>,
    pub i_stack_860: Array1<Real>,
    pub i_stack_8c0: Array1<Real>,
}

/// Recovered finite `get_kfock` source stage up to the onsite-FX vectors.
///
/// This is still a descriptor-level assembly product, not an enabled chemistry
/// contribution. It keeps the reviewed `var_760` line-1468 source, the
/// `iStack_920` product workspace, and the three onsite-FX source vectors
/// together so downstream source-field wiring can consume one ordered state.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockRecoveredSourceStage {
    pub source_column_count: usize,
    pub one_based_column: usize,
    pub var_760_after_line1468: Array2<Real>,
    pub i_stack_920: Array2<Real>,
    pub onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors,
    pub onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors,
}

/// Recovered finite `get_kfock` source state immediately before the outlined worker.
///
/// This extends [`GxtbKfockRecoveredSourceStage`] with the line-2524
/// explicit-zero DGEMM workspace. The zero-valued `iStack_c20` field is kept
/// because it is a reviewed source-setup event in the binary control flow.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockRecoveredPreWorkerStage {
    pub source_stage: GxtbKfockRecoveredSourceStage,
    pub i_stack_c20_after_line2524: Array2<Real>,
}

/// Borrowed hidden-stack fan-in passed to the x64 line-2541 outlined worker.
///
/// This is the descriptor boundary immediately before `fcn.08016cf2`: the
/// reviewed binary passes `var_760h`, `iStack_800`, `iStack_860`, and
/// `iStack_8c0` as the first four hidden stack arguments. The full worker
/// contribution remains gated at the downstream exchange-term boundary until
/// the output descriptors and paper-level chemistry labels are complete.
#[derive(Debug, Clone, Copy)]
pub struct GxtbKfockOutlinedWorkerFanIn<'a> {
    pub var_760: ArrayView2<'a, Real>,
    pub i_stack_800: ArrayView1<'a, Real>,
    pub i_stack_860: ArrayView1<'a, Real>,
    pub i_stack_8c0: ArrayView1<'a, Real>,
}

/// Scalar descriptors passed beside the line-2541 outlined-worker fan-in.
///
/// x64 `get_kfock` initializes `var_720h = 1` and `var_728h = 8` before the
/// source loop, and sets `var_878h` to `0.5` for one-column sources or `1.0`
/// otherwise. These are still recovered call descriptors, not final
/// paper-level names for the worker's output-side chemistry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockOutlinedWorkerCallScalars {
    pub one_based_column: usize,
    pub var_878_scale: Real,
    pub var_720_unit_stride: usize,
    pub var_728_byte_stride: usize,
}

/// Borrowed line-2541 outlined-worker call boundary.
///
/// This combines the hidden input descriptors with the recovered scalar
/// descriptors visible at the call site. It deliberately stops before the
/// worker loop and output writeback; unresolved paper/SI contributions remain
/// represented downstream with named `0.0` gates until binary wiring is proven.
#[derive(Debug, Clone, Copy)]
pub struct GxtbKfockOutlinedWorkerCallState<'a> {
    pub fan_in: GxtbKfockOutlinedWorkerFanIn<'a>,
    pub scalars: GxtbKfockOutlinedWorkerCallScalars,
}

/// Fan-in-backed source views for the `fcn.08016cf2` scalar source loops.
///
/// This is the first value-producing layer below SI Eqs. 150-156. It only
/// lowers source fields whose descriptor ownership is already recovered from
/// the pre-worker stage: `-0x9c8`/`-0x968` from `iStack_8c0`,
/// `-0x9b0`/`-0x910` from `iStack_800`, and `-0x9d0`/`-0x908` from
/// `iStack_860`. The current `var_4a8`, current `iStack_d0`, and mixed
/// `var_760` views remain caller-owned until their source-window producers are
/// proved separately.
#[derive(Debug, Clone)]
pub struct GxtbKfockOutlinedWorkerFanInSourceViewCache<'a> {
    pub row_offset_index: usize,
    pub outer_source_index: usize,
    pub source_count: usize,
    pub left_source_i_stack_8c0: ArrayView1<'a, Real>,
    pub right_source_i_stack_800: ArrayView1<'a, Real>,
    pub quadratic_source_i_stack_860: ArrayView1<'a, Real>,
    pub left_column_scale_i_stack_800: Real,
    pub right_column_scale_i_stack_8c0: Real,
    pub quadratic_column_scale_i_stack_860: Real,
}

/// Build the three recovered onsite-FX source fields from x64 `get_kfock`.
pub fn gxtb_get_kfock_onsite_fx_source_fields(
    i_stack_800: ArrayView2<'_, Real>,
    i_stack_860: ArrayView2<'_, Real>,
    i_stack_8c0: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockOnsiteFxSourceFields> {
    let mut i_stack_520 = Array2::zeros(i_stack_800.dim());
    let mut i_stack_580 = Array2::zeros(i_stack_860.dim());
    let mut i_stack_5e0 = Array2::zeros(i_stack_8c0.dim());

    gxtb_source_field_onsite_fx_symv_columns(&mut i_stack_520, i_stack_800, basis, tensor)?;
    gxtb_source_field_onsite_fx_symv_columns(&mut i_stack_580, i_stack_860, basis, tensor)?;
    gxtb_source_field_onsite_fx_symv_columns(&mut i_stack_5e0, i_stack_8c0, basis, tensor)?;

    Ok(GxtbKfockOnsiteFxSourceFields {
        i_stack_520,
        i_stack_580,
        i_stack_5e0,
    })
}

/// Build the three recovered single-column inputs to the onsite-FX source calls.
///
/// This ports the source producers visible before x64 calls 1529, 1582, and
/// 2505 without applying the onsite-FX tensor. These vectors are the explicit
/// descriptor sources that later feed the outlined worker fan-in.
pub fn gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
    var_4a8: ArrayView2<'_, Real>,
    one_based_column: usize,
    var_760: ArrayView2<'_, Real>,
    i_stack_920: ArrayView2<'_, Real>,
) -> Result<GxtbKfockOnsiteFxInputVectors> {
    Ok(GxtbKfockOnsiteFxInputVectors {
        i_stack_800: gxtb_get_kfock_var4a8_current_column_source(var_4a8, one_based_column)?,
        i_stack_860: gxtb_get_kfock_var760_diagonal_source(var_760)?,
        i_stack_8c0: gxtb_get_kfock_istack920_row_sum_source(i_stack_920)?,
    })
}

/// Build the three recovered single-column onsite-FX source vectors.
///
/// This composes the source producers recovered from the x64 finite
/// `get_kfock` setup:
/// - lines 1487-1495/1510-1512: `var_4a8 -> iStack_800`,
/// - lines 1543-1550/1564-1566: `var_760` diagonal -> `iStack_860`,
/// - lines 2274-2490: `iStack_920` row sum -> `iStack_8c0`,
/// then applies the three `onsite_fx_symv` calls at lines 1529, 1582, and
/// 2505. It is a source-stage wiring boundary only; the downstream
/// BO/onsite-RI Hadamard chemistry branch stays zero-gated until the remaining
/// source tensors and scalar selectors are assigned.
pub fn gxtb_get_kfock_onsite_fx_source_vectors_from_recovered_producers(
    var_4a8: ArrayView2<'_, Real>,
    one_based_column: usize,
    var_760: ArrayView2<'_, Real>,
    i_stack_920: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockOnsiteFxSourceVectors> {
    let inputs = gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
        var_4a8,
        one_based_column,
        var_760,
        i_stack_920,
    )?;

    let mut i_stack_520 = Array1::zeros(basis.nao);
    let mut i_stack_580 = Array1::zeros(basis.nao);
    let mut i_stack_5e0 = Array1::zeros(basis.nao);
    gxtb_onsite_fx_tensor_symv(
        i_stack_520
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .i_stack_800
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;
    gxtb_onsite_fx_tensor_symv(
        i_stack_580
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .i_stack_860
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;
    gxtb_onsite_fx_tensor_symv(
        i_stack_5e0
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .i_stack_8c0
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;

    Ok(GxtbKfockOnsiteFxSourceVectors {
        i_stack_520,
        i_stack_580,
        i_stack_5e0,
    })
}

/// Compose the recovered finite `get_kfock` source stage from `var_4a0h`.
///
/// The reviewed x64 order is:
/// - line 1468: `var_760 = wrap_dsymm(var_4a0h, var_c80h, ...)`,
/// - lines 2084/2254: `iStack_920 = var_760 * source_factor`,
/// - lines 1529/1582/2505: the three onsite-FX source-vector calls.
///
/// The companion product descriptor is still not assigned a final BO/onsite-RI
/// chemistry label, so callers pass it explicitly as `i_stack_920_source_factor`.
/// This helper only fixes the recovered ordering and safe shape validation.
pub fn gxtb_get_kfock_recovered_source_stage_from_var4a0(
    var_4a0: ArrayView2<'_, Real>,
    var_c80: ArrayView2<'_, Real>,
    var_760_scratch: ArrayView2<'_, Real>,
    var_4a8: ArrayView2<'_, Real>,
    one_based_column: usize,
    i_stack_920_source_factor: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredSourceStage> {
    let var_760_after_line1468 =
        gxtb_get_kfock_apply_var4a0_line1468_dsymm_update(var_4a0, var_c80, var_760_scratch)?;
    let i_stack_920 = gxtb_get_kfock_istack920_product_source(
        var_760_after_line1468.view(),
        i_stack_920_source_factor,
    )?;
    let onsite_fx_inputs = gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
        var_4a8,
        one_based_column,
        var_760_after_line1468.view(),
        i_stack_920.view(),
    )?;

    let mut i_stack_520 = Array1::zeros(basis.nao);
    let mut i_stack_580 = Array1::zeros(basis.nao);
    let mut i_stack_5e0 = Array1::zeros(basis.nao);
    gxtb_onsite_fx_tensor_symv(
        i_stack_520
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        onsite_fx_inputs
            .i_stack_800
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;
    gxtb_onsite_fx_tensor_symv(
        i_stack_580
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        onsite_fx_inputs
            .i_stack_860
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;
    gxtb_onsite_fx_tensor_symv(
        i_stack_5e0
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        onsite_fx_inputs
            .i_stack_8c0
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;
    let onsite_fx_vectors = GxtbKfockOnsiteFxSourceVectors {
        i_stack_520,
        i_stack_580,
        i_stack_5e0,
    };

    Ok(GxtbKfockRecoveredSourceStage {
        source_column_count: var_4a8.ncols(),
        one_based_column,
        var_760_after_line1468,
        i_stack_920,
        onsite_fx_inputs,
        onsite_fx_vectors,
    })
}

/// Compose the recovered source stage with `var_4a0h` as the `iStack_920`
/// product RHS.
///
/// The x64 optimized product blocks seed the second product cursor from
/// `var_4a0h` data and strides before storing
/// `iStack_920 = var_760 * var_4a0`. This helper names that recovered backing
/// source while still leaving the final BO/onsite-RI chemistry label and branch
/// activation to the caller.
pub fn gxtb_get_kfock_recovered_source_stage_with_var4a0_source_factor(
    var_4a0: ArrayView2<'_, Real>,
    var_c80: ArrayView2<'_, Real>,
    var_760_scratch: ArrayView2<'_, Real>,
    var_4a8: ArrayView2<'_, Real>,
    one_based_column: usize,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredSourceStage> {
    gxtb_get_kfock_recovered_source_stage_from_var4a0(
        var_4a0,
        var_c80,
        var_760_scratch,
        var_4a8,
        one_based_column,
        var_4a0,
        basis,
        tensor,
    )
}

/// Compose recovered finite `get_kfock` setup through the line-2524 DGEMM.
///
/// The result is the ordered source state immediately before the line-2541
/// `fcn.08016cf2` outlined worker call. Line 2524 remains an explicit
/// zero-scaled source update: `0.0 * (var_760 * var_4a0) + 0.0 * iStack_c20`.
/// Keeping the workspace present avoids erasing a binary-observed setup event
/// while still preserving the default zero multiplier.
pub fn gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0(
    var_4a0: ArrayView2<'_, Real>,
    var_c80: ArrayView2<'_, Real>,
    var_760_scratch: ArrayView2<'_, Real>,
    var_4a8: ArrayView2<'_, Real>,
    one_based_column: usize,
    i_stack_920_source_factor: ArrayView2<'_, Real>,
    i_stack_c20_scratch: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredPreWorkerStage> {
    let source_stage = gxtb_get_kfock_recovered_source_stage_from_var4a0(
        var_4a0,
        var_c80,
        var_760_scratch,
        var_4a8,
        one_based_column,
        i_stack_920_source_factor,
        basis,
        tensor,
    )?;
    let i_stack_c20_after_line2524 = gxtb_get_kfock_apply_line2524_zero_dgemm_update(
        source_stage.var_760_after_line1468.view(),
        var_4a0,
        i_stack_c20_scratch,
    )?;

    Ok(GxtbKfockRecoveredPreWorkerStage {
        source_stage,
        i_stack_c20_after_line2524,
    })
}

/// Compose the recovered pre-worker setup with `var_4a0h` as the `iStack_920`
/// product RHS.
///
/// This extends
/// [`gxtb_get_kfock_recovered_source_stage_with_var4a0_source_factor`] with the
/// reviewed line-2524 zero-DGEMM workspace, preserving binary setup order
/// without enabling the unresolved exchange contribution.
pub fn gxtb_get_kfock_recovered_pre_worker_stage_with_var4a0_source_factor(
    var_4a0: ArrayView2<'_, Real>,
    var_c80: ArrayView2<'_, Real>,
    var_760_scratch: ArrayView2<'_, Real>,
    var_4a8: ArrayView2<'_, Real>,
    one_based_column: usize,
    i_stack_c20_scratch: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredPreWorkerStage> {
    let source_stage = gxtb_get_kfock_recovered_source_stage_with_var4a0_source_factor(
        var_4a0,
        var_c80,
        var_760_scratch,
        var_4a8,
        one_based_column,
        basis,
        tensor,
    )?;
    let i_stack_c20_after_line2524 = gxtb_get_kfock_apply_line2524_zero_dgemm_update(
        source_stage.var_760_after_line1468.view(),
        var_4a0,
        i_stack_c20_scratch,
    )?;

    Ok(GxtbKfockRecoveredPreWorkerStage {
        source_stage,
        i_stack_c20_after_line2524,
    })
}

/// Compose the recovered finite `get_kfock` source stage from density and overlap.
///
/// ARM64 `mfx-get-kfock` runtime dumps record the call registers as
/// `x3 = density` and `x4 = overlap`. The matching x64 decompile lowers those
/// arguments to `arg4 -> var_4a8h` and `arg5 -> var_4a0h`; line 1468 then
/// computes `var_760 = wrap_dsymm(var_4a0h, var_c80h, ...)`, where `var_c80h`
/// is the current rank-lowered density spin slice selected from `var_4a8h`.
/// This helper locks that descriptor-role mapping into one safe Rust boundary
/// while keeping the still-unassigned `iStack_920` source factor explicit.
pub fn gxtb_get_kfock_recovered_source_stage_from_density_overlap_spin_slice(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    var_760_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    i_stack_920_source_factor: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredSourceStage> {
    validate_gxtb_get_kfock_density_overlap_spin_slice(
        density_spin_slice,
        overlap,
        basis,
        "source stage",
    )?;

    gxtb_get_kfock_recovered_source_stage_from_var4a0(
        overlap,
        density_spin_slice,
        var_760_scratch,
        density_spin_slice,
        one_based_density_column,
        i_stack_920_source_factor,
        basis,
        tensor,
    )
}

/// Compose the recovered finite `get_kfock` source stage from density/overlap
/// and a descriptor-selected `iStack_920` source factor.
///
/// This is the same runtime/decompile role mapping as
/// [`gxtb_get_kfock_recovered_source_stage_from_density_overlap_spin_slice`],
/// but the second operand of the line-2084/2254 product is selected with the
/// recovered x64 descriptor arithmetic instead of being supplied as a
/// pre-shaped matrix.
pub fn gxtb_get_kfock_recovered_source_stage_from_density_overlap_and_source_factor_descriptor(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    var_760_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    source_factor_data: &[Real],
    source_factor: GxtbKfockSourceFactorDescriptorInput,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredSourceStage> {
    let source_factor =
        gxtb_get_kfock_istack920_source_factor_view(source_factor_data, source_factor)?;
    gxtb_get_kfock_recovered_source_stage_from_density_overlap_spin_slice(
        density_spin_slice,
        overlap,
        var_760_scratch,
        one_based_density_column,
        source_factor,
        basis,
        tensor,
    )
}

/// Compose recovered finite `get_kfock` pre-worker setup from density and overlap.
///
/// This is the pre-worker counterpart of
/// [`gxtb_get_kfock_recovered_source_stage_from_density_overlap_spin_slice`]:
/// it preserves the binary register mapping `density -> var_4a8/var_c80` and
/// `overlap -> var_4a0`, then keeps the decompiled line-2524 zero-DGEMM
/// workspace visible in the returned stage.
pub fn gxtb_get_kfock_recovered_pre_worker_stage_from_density_overlap_spin_slice(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    var_760_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    i_stack_920_source_factor: ArrayView2<'_, Real>,
    i_stack_c20_scratch: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredPreWorkerStage> {
    validate_gxtb_get_kfock_density_overlap_spin_slice(
        density_spin_slice,
        overlap,
        basis,
        "pre-worker stage",
    )?;

    gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0(
        overlap,
        density_spin_slice,
        var_760_scratch,
        density_spin_slice,
        one_based_density_column,
        i_stack_920_source_factor,
        i_stack_c20_scratch,
        basis,
        tensor,
    )
}

/// Compose recovered finite `get_kfock` pre-worker setup from density/overlap
/// and a descriptor-selected `iStack_920` source factor.
///
/// This keeps the binary `density -> var_4a8/var_c80` and
/// `overlap -> var_4a0` mapping, lowers the source-factor descriptor through
/// [`gxtb_get_kfock_istack920_source_factor_view`], and then preserves the
/// explicit line-2524 zero-DGEMM workspace.
pub fn gxtb_get_kfock_recovered_pre_worker_stage_from_density_overlap_and_source_factor_descriptor(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    var_760_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    source_factor_data: &[Real],
    source_factor: GxtbKfockSourceFactorDescriptorInput,
    i_stack_c20_scratch: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredPreWorkerStage> {
    let source_factor =
        gxtb_get_kfock_istack920_source_factor_view(source_factor_data, source_factor)?;
    gxtb_get_kfock_recovered_pre_worker_stage_from_density_overlap_spin_slice(
        density_spin_slice,
        overlap,
        var_760_scratch,
        one_based_density_column,
        source_factor,
        i_stack_c20_scratch,
        basis,
        tensor,
    )
}

fn validate_gxtb_get_kfock_density_overlap_spin_slice(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    basis: &BasisSet,
    stage: &str,
) -> Result<()> {
    let shape = density_spin_slice.dim();
    if shape.0 == 0 || shape.0 != shape.1 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock density/overlap {stage} needs a nonempty square density spin slice, got {:?}",
            density_spin_slice.dim()
        )));
    }
    if overlap.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock density/overlap {stage} needs overlap shape {:?}, got {:?}",
            shape,
            overlap.dim()
        )));
    }
    if shape.0 != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock density/overlap {stage} AO count {} does not match basis nao {}",
            shape.0, basis.nao
        )));
    }
    Ok(())
}

/// Expose the line-2541 `fcn.08016cf2` hidden fan-in from pre-worker state.
///
/// The returned views intentionally borrow the descriptor-level state rather
/// than allocating or recomputing it. This helper only maps the already
/// reviewed setup into the worker call order; it does not execute the worker
/// and does not enable the inactive recovered `get_kfock` Hadamard branch.
pub fn gxtb_get_kfock_outlined_worker_fan_in_from_pre_worker_stage<'a>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
) -> GxtbKfockOutlinedWorkerFanIn<'a> {
    GxtbKfockOutlinedWorkerFanIn {
        var_760: stage.source_stage.var_760_after_line1468.view(),
        i_stack_800: stage.source_stage.onsite_fx_inputs.i_stack_800.view(),
        i_stack_860: stage.source_stage.onsite_fx_inputs.i_stack_860.view(),
        i_stack_8c0: stage.source_stage.onsite_fx_inputs.i_stack_8c0.view(),
    }
}

/// Recover the scalar descriptor values passed to line-2541 `fcn.08016cf2`.
///
/// The scale branch is from x64 lines 1277-1283. The worker loop itself starts
/// at one (`var_798h._4_4_ = 1`) and runs over the source column count, so a
/// zero or out-of-range column has no corresponding binary worker call.
pub fn gxtb_get_kfock_outlined_worker_call_scalars(
    var_4a8_column_count: usize,
    one_based_column: usize,
) -> Result<GxtbKfockOutlinedWorkerCallScalars> {
    if var_4a8_column_count == 0 {
        return Err(Error::InvalidInput(
            "g-xTB get_kfock outlined worker needs at least one var_4a8 source column".into(),
        ));
    }
    if one_based_column == 0 || one_based_column > var_4a8_column_count {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock outlined worker one-based column {one_based_column} is outside 1..={var_4a8_column_count}"
        )));
    }

    Ok(GxtbKfockOutlinedWorkerCallScalars {
        one_based_column,
        var_878_scale: if var_4a8_column_count < 2 { 0.5 } else { 1.0 },
        var_720_unit_stride: 1,
        var_728_byte_stride: 8,
    })
}

/// Build the borrowed line-2541 call boundary from recovered pre-worker state.
pub fn gxtb_get_kfock_outlined_worker_call_state_from_pre_worker_stage<'a>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
) -> Result<GxtbKfockOutlinedWorkerCallState<'a>> {
    Ok(GxtbKfockOutlinedWorkerCallState {
        fan_in: gxtb_get_kfock_outlined_worker_fan_in_from_pre_worker_stage(stage),
        scalars: gxtb_get_kfock_outlined_worker_call_scalars(
            stage.source_stage.source_column_count,
            stage.source_stage.one_based_column,
        )?,
    })
}

/// Select fan-in-backed source vectors from the recovered pre-worker stage.
///
/// The x64 seed block for `fcn.08016cf2` builds row-offset views
/// `-0x9c8`, `-0x9b0`, and `-0x9d0`, plus outer-source scalar reads
/// `-0x968`, `-0x910`, and `-0x908`. The `-0x968`/`-0x910` scalar reads are
/// multiplied by the recovered `var_878` scale, while `-0x908` is not. This is
/// value plumbing for the SI Eqs. 150-156 dense exchange worker, not final
/// BO/onsite-RI/onsite-FX/MFX labeling.
pub fn gxtb_get_kfock_outlined_worker_fan_in_source_view_cache_from_pre_worker_stage<'a>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    row_offset_index: usize,
    outer_source_index: usize,
    source_count: usize,
) -> Result<GxtbKfockOutlinedWorkerFanInSourceViewCache<'a>> {
    let call_state = gxtb_get_kfock_outlined_worker_call_state_from_pre_worker_stage(stage)?;
    gxtb_get_kfock_outlined_worker_fan_in_source_view_cache_from_call_state(
        call_state,
        row_offset_index,
        outer_source_index,
        source_count,
    )
}

fn gxtb_get_kfock_outlined_worker_fan_in_source_view_cache_from_call_state<'a>(
    call_state: GxtbKfockOutlinedWorkerCallState<'a>,
    row_offset_index: usize,
    outer_source_index: usize,
    source_count: usize,
) -> Result<GxtbKfockOutlinedWorkerFanInSourceViewCache<'a>> {
    let left_source_i_stack_8c0 = gxtb_get_kfock_outlined_worker_fan_in_window(
        "-0x9c8 iStack_8c0 row-offset source",
        call_state.fan_in.i_stack_8c0,
        row_offset_index,
        source_count,
    )?;
    let right_source_i_stack_800 = gxtb_get_kfock_outlined_worker_fan_in_window(
        "-0x9b0 iStack_800 row-offset source",
        call_state.fan_in.i_stack_800,
        row_offset_index,
        source_count,
    )?;
    let quadratic_source_i_stack_860 = gxtb_get_kfock_outlined_worker_fan_in_window(
        "-0x9d0 iStack_860 row-offset source",
        call_state.fan_in.i_stack_860,
        row_offset_index,
        source_count,
    )?;
    let left_column_scale_i_stack_800 = call_state.scalars.var_878_scale
        * gxtb_get_kfock_outlined_worker_fan_in_scalar(
            "-0x910 iStack_800 outer-source scale",
            call_state.fan_in.i_stack_800,
            outer_source_index,
        )?;
    let right_column_scale_i_stack_8c0 = call_state.scalars.var_878_scale
        * gxtb_get_kfock_outlined_worker_fan_in_scalar(
            "-0x968 iStack_8c0 outer-source scale",
            call_state.fan_in.i_stack_8c0,
            outer_source_index,
        )?;
    let quadratic_column_scale_i_stack_860 = gxtb_get_kfock_outlined_worker_fan_in_scalar(
        "-0x908 iStack_860 outer-source scale",
        call_state.fan_in.i_stack_860,
        outer_source_index,
    )?;

    for (label, value) in [
        (
            "-0x910 iStack_800 outer-source scale * var_878",
            left_column_scale_i_stack_800,
        ),
        (
            "-0x968 iStack_8c0 outer-source scale * var_878",
            right_column_scale_i_stack_8c0,
        ),
        (
            "-0x908 iStack_860 outer-source scale",
            quadratic_column_scale_i_stack_860,
        ),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    Ok(GxtbKfockOutlinedWorkerFanInSourceViewCache {
        row_offset_index,
        outer_source_index,
        source_count,
        left_source_i_stack_8c0,
        right_source_i_stack_800,
        quadratic_source_i_stack_860,
        left_column_scale_i_stack_800,
        right_column_scale_i_stack_8c0,
        quadratic_column_scale_i_stack_860,
    })
}

fn gxtb_get_kfock_outlined_worker_fan_in_window<'a>(
    label: &str,
    source: ArrayView1<'a, Real>,
    start: usize,
    count: usize,
) -> Result<ArrayView1<'a, Real>> {
    let end = start.checked_add(count).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} row-offset window overflows: {start} + {count}"
        ))
    })?;
    if end > source.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} row-offset window {start}..{end} exceeds length {}",
            source.len()
        )));
    }
    let view = source.slice_move(s![start..end]);
    for (offset, value) in view.iter().enumerate() {
        validate_kfock_outlined_worker_scalar(&format!("{label}[{}]", start + offset), *value)?;
    }
    Ok(view)
}

fn gxtb_get_kfock_outlined_worker_fan_in_scalar(
    label: &str,
    source: ArrayView1<'_, Real>,
    index: usize,
) -> Result<Real> {
    let value = source.get(index).copied().ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} outer-source index {index} exceeds length {}",
            source.len()
        ))
    })?;
    validate_kfock_outlined_worker_scalar(label, value)?;
    Ok(value)
}

/// Build Hadamard alias inputs from the recovered pre-worker source stage.
///
/// Cluster 1 consumes `var_760` from the recovered line-1468 source state.
/// The later cluster-2 `iStack_d0` and cluster-3 `var_4a8` current matrix
/// slices are deliberately explicit caller inputs: their producer loop is still
/// decompile-gated and must not be guessed from the pre-worker stage.
pub fn gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage<'a>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    cluster2_current_i_stack_d0: ArrayView2<'a, Real>,
    cluster3_current_var_4a8: ArrayView2<'a, Real>,
) -> Result<GxtbKfockHadamardAliasInputs<'a>> {
    let expected_shape = stage.source_stage.var_760_after_line1468.raw_dim();
    if cluster2_current_i_stack_d0.raw_dim() != expected_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-2 current iStack_d0 source shape {:?} does not match recovered var_760 shape {:?}",
            cluster2_current_i_stack_d0.raw_dim(),
            expected_shape
        )));
    }
    if cluster3_current_var_4a8.raw_dim() != expected_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-3 current var_4a8 source shape {:?} does not match recovered var_760 shape {:?}",
            cluster3_current_var_4a8.raw_dim(),
            expected_shape
        )));
    }
    Ok(GxtbKfockHadamardAliasInputs {
        var_760: Some(stage.source_stage.var_760_after_line1468.view()),
        cluster2_current_i_stack_d0: Some(cluster2_current_i_stack_d0),
        cluster3_current_var_4a8: Some(cluster3_current_var_4a8),
    })
}

/// Matrix transpose selector matching `ref/tblite` `wrap_dgemm` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbSourceFieldTranspose {
    None,
    Transpose,
}

/// Symmetric-matrix side selector matching BLAS `dsymm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbSourceFieldSymmSide {
    Left,
    Right,
}

/// Symmetric-matrix storage selector matching BLAS `uplo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbSourceFieldTriangle {
    Upper,
    Lower,
}

/// Safe Rust source-field port of `ref/tblite` `wrap_dgemm`.
///
/// The open wrapper defaults to `transa='n'`, `transb='n'`, `alpha=1`, and
/// `beta=0`, then calls BLAS `dgemm` as `C = alpha * op(A) * op(B) + beta * C`.
/// The closed g-xTB `get_kfock` source setup calls the same wrapper before
/// later Hadamard helpers, so this routine keeps a source-field equivalent in
/// production Rust without using external LAPACK/BLAS.
pub fn gxtb_source_field_dgemm(
    amat: ArrayView2<'_, Real>,
    bmat: ArrayView2<'_, Real>,
    cmat: ArrayView2<'_, Real>,
    transa: GxtbSourceFieldTranspose,
    transb: GxtbSourceFieldTranspose,
    alpha: Real,
    beta: Real,
) -> Result<Array2<Real>> {
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dgemm needs finite alpha/beta, got alpha={alpha} beta={beta}"
        )));
    }
    let (m, k_a) = source_field_op_shape(amat, transa);
    let (k_b, n) = source_field_op_shape(bmat, transb);
    if k_a != k_b || cmat.dim() != (m, n) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dgemm shape mismatch: op(A)=({m}, {k_a}), op(B)=({k_b}, {n}), C={:?}",
            cmat.dim()
        )));
    }

    let mut out = Array2::zeros((m, n));
    for row in 0..m {
        for col in 0..n {
            let c_value = cmat[[row, col]];
            if !c_value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB get_kfock source-field dgemm C({row},{col}) must be finite, got {c_value}"
                )));
            }
            let mut acc = 0.0;
            for inner in 0..k_a {
                let a_value = source_field_op_value(amat, transa, row, inner);
                let b_value = source_field_op_value(bmat, transb, inner, col);
                if !a_value.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB get_kfock source-field dgemm op(A)({row},{inner}) must be finite, got {a_value}"
                    )));
                }
                if !b_value.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB get_kfock source-field dgemm op(B)({inner},{col}) must be finite, got {b_value}"
                    )));
                }
                acc += a_value * b_value;
            }
            let value = alpha * acc + beta * c_value;
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB get_kfock source-field dgemm result({row},{col}) is invalid: {value}"
                )));
            }
            out[[row, col]] = value;
        }
    }

    Ok(out)
}

/// Safe Rust source-field port of the closed g-xTB `wrap_dsymm` call.
///
/// The x64 decompile of `tblite_blas_level3_mp_wrap_dsymm_.a` shows defaults
/// `side='l'`, `uplo='u'`, `alpha=1`, `beta=0`, followed by a BLAS `dsymm`
/// call. This keeps that source-field primitive available to the recovered
/// `get_kfock` pipeline as `C = alpha * A_sym * B + beta * C` for
/// [`GxtbSourceFieldSymmSide::Left`] or
/// `C = alpha * B * A_sym + beta * C` for
/// [`GxtbSourceFieldSymmSide::Right`].
pub fn gxtb_source_field_dsymm(
    symmat: ArrayView2<'_, Real>,
    bmat: ArrayView2<'_, Real>,
    cmat: ArrayView2<'_, Real>,
    side: GxtbSourceFieldSymmSide,
    triangle: GxtbSourceFieldTriangle,
    alpha: Real,
    beta: Real,
) -> Result<Array2<Real>> {
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dsymm needs finite alpha/beta, got alpha={alpha} beta={beta}"
        )));
    }
    let (m, n) = bmat.dim();
    if cmat.dim() != (m, n) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dsymm needs B/C matrices with the same shape, got B={:?} C={:?}",
            bmat.dim(),
            cmat.dim()
        )));
    }
    let sym_extent = match side {
        GxtbSourceFieldSymmSide::Left => m,
        GxtbSourceFieldSymmSide::Right => n,
    };
    if symmat.dim() != (sym_extent, sym_extent) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dsymm shape mismatch: side={side:?} needs symmetric A=({sym_extent}, {sym_extent}), got A={:?}, B={:?}, C={:?}",
            symmat.dim(),
            bmat.dim(),
            cmat.dim()
        )));
    }

    let mut out = Array2::zeros((m, n));
    for row in 0..m {
        for col in 0..n {
            let c_value = cmat[[row, col]];
            if !c_value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB get_kfock source-field dsymm C({row},{col}) must be finite, got {c_value}"
                )));
            }

            let mut acc = 0.0;
            match side {
                GxtbSourceFieldSymmSide::Left => {
                    for inner in 0..m {
                        let (a_value, a_row, a_col) =
                            source_field_sym_value(symmat, triangle, row, inner);
                        if !a_value.is_finite() {
                            return Err(Error::InvalidInput(format!(
                                "g-xTB get_kfock source-field dsymm A({a_row},{a_col}) must be finite, got {a_value}"
                            )));
                        }
                        let b_value = bmat[[inner, col]];
                        if !b_value.is_finite() {
                            return Err(Error::InvalidInput(format!(
                                "g-xTB get_kfock source-field dsymm B({inner},{col}) must be finite, got {b_value}"
                            )));
                        }
                        acc += a_value * b_value;
                    }
                }
                GxtbSourceFieldSymmSide::Right => {
                    for inner in 0..n {
                        let b_value = bmat[[row, inner]];
                        if !b_value.is_finite() {
                            return Err(Error::InvalidInput(format!(
                                "g-xTB get_kfock source-field dsymm B({row},{inner}) must be finite, got {b_value}"
                            )));
                        }
                        let (a_value, a_row, a_col) =
                            source_field_sym_value(symmat, triangle, inner, col);
                        if !a_value.is_finite() {
                            return Err(Error::InvalidInput(format!(
                                "g-xTB get_kfock source-field dsymm A({a_row},{a_col}) must be finite, got {a_value}"
                            )));
                        }
                        acc += b_value * a_value;
                    }
                }
            }

            let value = alpha * acc + beta * c_value;
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB get_kfock source-field dsymm result({row},{col}) is invalid: {value}"
                )));
            }
            out[[row, col]] = value;
        }
    }

    Ok(out)
}

/// Apply the recovered line-1468 `var_4a0h` DSYMM source update.
///
/// The finite x64 `get_kfock` branch builds `var_c80h` from the current
/// `var_4a8h` descriptor, then calls
/// `wrap_dsymm(var_4a0h, var_c80h, var_760h, side=absent, uplo=absent,
/// alpha=absent, beta=absent)`. The Fortran wrapper defaults that to
/// left-side, upper-triangle, `alpha=1.0`, `beta=0.0`, so the scratch `var_760h`
/// is overwritten by the symmetric `var_4a0h * var_c80h` product.
pub fn gxtb_get_kfock_apply_var4a0_line1468_dsymm_update(
    var_4a0: ArrayView2<'_, Real>,
    var_c80: ArrayView2<'_, Real>,
    var_760_scratch: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    gxtb_source_field_dsymm(
        var_4a0,
        var_c80,
        var_760_scratch,
        GxtbSourceFieldSymmSide::Left,
        GxtbSourceFieldTriangle::Upper,
        1.0,
        0.0,
    )
}

/// Apply the recovered line-2524 explicit-zero DGEMM source update.
///
/// The x64 finite `get_kfock` branch calls
/// `wrap_dgemm(var_760h, var_4a0h, iStack_c20, transa=absent,
/// transb=absent, alpha=0.0, beta=absent)`. Since `wrap_dgemm` defaults an
/// absent `beta` to `0.0`, this evaluates the full descriptor-shaped operation
/// as `0.0 * (var_760 * var_4a0) + 0.0 * iStack_c20`. Keeping that explicit
/// multiplication here follows the paper/SI implementation policy for
/// binary-inactive or zero-scaled terms: validate and preserve the equation
/// shape instead of replacing it with an unlabeled zero fill.
pub fn gxtb_get_kfock_apply_line2524_zero_dgemm_update(
    var_760: ArrayView2<'_, Real>,
    var_4a0: ArrayView2<'_, Real>,
    i_stack_c20: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    gxtb_source_field_dgemm(
        var_760,
        var_4a0,
        i_stack_c20,
        GxtbSourceFieldTranspose::None,
        GxtbSourceFieldTranspose::None,
        0.0,
        0.0,
    )
}

/// Source fields produced by the recovered late `get_kfock` DSYMM/DGEMM segment.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockDsymmDgemmSourceFields {
    pub var_760_after_line_3220: Array2<Real>,
    pub i_stack_980_after_line_3244: Array2<Real>,
}

/// Source fields produced by the recovered post-cluster3 `var_4a0h` sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockPostCluster3Var4A0SourceFields {
    pub var_760_after_line_3211: Array2<Real>,
    pub var_760_after_line_3220: Array2<Real>,
    pub i_stack_980_after_line_3244: Array2<Real>,
    pub i_stack_628_after_line_3283: Array2<Real>,
    pub scatter_target_after_line_3297: Array1<Real>,
}

/// Apply x64 `get_kfock` source setup lines 3220 and 3244.
///
/// The reviewed decompile has:
/// - line 3220:
///   `wrap_dsymm(var_4a0h, iStack_920, var_760h, ..., alpha=1, beta=0)`
/// - line 3244:
///   `wrap_dgemm(var_760h, var_4a0h, iStack_980, ..., alpha=1, beta=0)`
///
/// This reducer keeps all descriptors explicit, because `var_4a0h`/`iStack_920`
/// still need final chemistry labels. It only fixes the recovered BLAS-like
/// source-field order in safe Rust, using the same pure Rust wrappers as the
/// smaller primitive tests.
pub fn gxtb_get_kfock_apply_recovered_dsymm_dgemm_segment(
    line_3220_symmetric: ArrayView2<'_, Real>,
    i_stack_920: ArrayView2<'_, Real>,
    var_760_scratch: ArrayView2<'_, Real>,
    line_3244_rhs: ArrayView2<'_, Real>,
    i_stack_980_scratch: ArrayView2<'_, Real>,
) -> Result<GxtbKfockDsymmDgemmSourceFields> {
    let var_760_after_line_3220 = gxtb_source_field_dsymm(
        line_3220_symmetric,
        i_stack_920,
        var_760_scratch,
        GxtbSourceFieldSymmSide::Left,
        GxtbSourceFieldTriangle::Upper,
        1.0,
        0.0,
    )?;
    let i_stack_980_after_line_3244 = gxtb_source_field_dgemm(
        var_760_after_line_3220.view(),
        line_3244_rhs,
        i_stack_980_scratch,
        GxtbSourceFieldTranspose::None,
        GxtbSourceFieldTranspose::None,
        1.0,
        0.0,
    )?;

    Ok(GxtbKfockDsymmDgemmSourceFields {
        var_760_after_line_3220,
        i_stack_980_after_line_3244,
    })
}

/// Apply the recovered line-3220/3244 segment with `var_4a0h` as both operands.
///
/// The x64 decompile passes `var_4a0h` to the line-3220 `wrap_dsymm` as the
/// symmetric descriptor and again to the line-3244 `wrap_dgemm` as the RHS
/// descriptor. This wrapper names that shared recovered source without
/// assigning the final BO/onsite-RI chemistry label.
pub fn gxtb_get_kfock_apply_var4a0_dsymm_dgemm_segment(
    var_4a0: ArrayView2<'_, Real>,
    i_stack_920: ArrayView2<'_, Real>,
    var_760_scratch: ArrayView2<'_, Real>,
    i_stack_980_scratch: ArrayView2<'_, Real>,
) -> Result<GxtbKfockDsymmDgemmSourceFields> {
    gxtb_get_kfock_apply_recovered_dsymm_dgemm_segment(
        var_4a0,
        i_stack_920,
        var_760_scratch,
        var_4a0,
        i_stack_980_scratch,
    )
}

/// Apply the recovered post-cluster3 `var_4a0h` source-update sequence.
///
/// After the cluster-3 Hadamard helpers, x64 finite `get_kfock` executes:
/// - line 3211: `var_760 += 0.25 * iStack_520[col] * var_4a0`
/// - lines 3220/3244: `var_760 = var_4a0 * iStack_920`, then
///   `iStack_980 = var_760 * var_4a0`
/// - lines 3283/3297: `iStack_628 += 0.5 * iStack_580[col] * var_4a0`,
///   then scatter `0.25 * iStack_5e0` into the caller-selected target slots.
///
/// The line-3220 DSYMM has `beta=0`, so it overwrites the line-3211
/// `var_760` matrix. This wrapper returns both states to keep the recovered
/// order auditable while avoiding another caller-side orchestration layer.
pub fn gxtb_get_kfock_apply_cluster3_post_hadamard_var4a0_sequence(
    var_760: ArrayView2<'_, Real>,
    var_4a0: ArrayView2<'_, Real>,
    i_stack_920: ArrayView2<'_, Real>,
    i_stack_520_scales: ArrayView1<'_, Real>,
    i_stack_580_scales: ArrayView1<'_, Real>,
    i_stack_5e0: ArrayView1<'_, Real>,
    i_stack_980_scratch: ArrayView2<'_, Real>,
    i_stack_628_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
) -> Result<GxtbKfockPostCluster3Var4A0SourceFields> {
    let mut var_760_after_line_3211 = var_760.to_owned();
    gxtb_get_kfock_apply_var4a0_line3211_daxpy_update(
        &mut var_760_after_line_3211,
        var_4a0,
        i_stack_520_scales,
    )?;

    let dsymm_dgemm = gxtb_get_kfock_apply_var4a0_dsymm_dgemm_segment(
        var_4a0,
        i_stack_920,
        var_760_after_line_3211.view(),
        i_stack_980_scratch,
    )?;

    let mut i_stack_628_after_line_3283 = i_stack_628_scratch.to_owned();
    let mut scatter_target_after_line_3297 = scatter_target.to_owned();
    gxtb_get_kfock_apply_var4a0_line3283_daxpy_and_scatter(
        &mut i_stack_628_after_line_3283,
        var_4a0,
        i_stack_580_scales,
        scatter_target_after_line_3297.view_mut(),
        i_stack_5e0,
        scatter_target_indices,
    )?;

    Ok(GxtbKfockPostCluster3Var4A0SourceFields {
        var_760_after_line_3211,
        var_760_after_line_3220: dsymm_dgemm.var_760_after_line_3220,
        i_stack_980_after_line_3244: dsymm_dgemm.i_stack_980_after_line_3244,
        i_stack_628_after_line_3283,
        scatter_target_after_line_3297,
    })
}

fn source_field_op_shape(
    matrix: ArrayView2<'_, Real>,
    transpose: GxtbSourceFieldTranspose,
) -> (usize, usize) {
    match transpose {
        GxtbSourceFieldTranspose::None => matrix.dim(),
        GxtbSourceFieldTranspose::Transpose => (matrix.ncols(), matrix.nrows()),
    }
}

fn source_field_op_value(
    matrix: ArrayView2<'_, Real>,
    transpose: GxtbSourceFieldTranspose,
    row: usize,
    col: usize,
) -> Real {
    match transpose {
        GxtbSourceFieldTranspose::None => matrix[[row, col]],
        GxtbSourceFieldTranspose::Transpose => matrix[[col, row]],
    }
}

fn source_field_sym_value(
    matrix: ArrayView2<'_, Real>,
    triangle: GxtbSourceFieldTriangle,
    row: usize,
    col: usize,
) -> (Real, usize, usize) {
    let (source_row, source_col) = match triangle {
        GxtbSourceFieldTriangle::Upper => {
            if row <= col {
                (row, col)
            } else {
                (col, row)
            }
        }
        GxtbSourceFieldTriangle::Lower => {
            if row >= col {
                (row, col)
            } else {
                (col, row)
            }
        }
    };
    (matrix[[source_row, source_col]], source_row, source_col)
}

/// Decompiled `get_kfock` Hadamard helper kind.
///
/// These labels come from
/// `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.md`
/// and describe only the finite-branch helper choreography. The source
/// matrices and scale descriptors are still explicit caller inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockHadamardOp {
    Shell,
    Atom,
    OnsiteFx,
    OnsiteRi,
}

/// Recovered x64 matrix descriptor labels feeding the finite `get_kfock` clusters.
///
/// These are intentionally not chemistry names yet. They identify reviewed
/// Rizin stack descriptors from
/// `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.md`
/// so the next source-field port can stay tied to decompiled evidence while
/// the numerical source formulas are recovered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockRecoveredDescriptor {
    Var760,
    VarC80,
    Var4A0,
    Var4A8,
    Var4B0,
    Var4B8,
    Var720,
    Var728,
    Var798,
    Var878,
    IStack920,
    IStack520,
    IStack800,
    IStack580,
    IStack860,
    IStack5e0,
    IStack628,
    IStack670,
    IStack6b8,
    IStack700,
    IStack8c0,
    IStackC20,
    IStackD0,
    IStack980,
    IStackBc0,
    IStackB60,
    IStackB00,
    IStackAa0,
    IStackA40,
    IStack9e0,
    Var6D0,
    Var6E0,
    Var6E8,
    Var6F0,
    Var6F8,
    Var708,
    Var710,
}

/// Recovered x64 exchange-object slots consumed by Hadamard helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockRecoveredObjectSlot {
    /// Shell-helper extent descriptor, passed as visible arg1 `object + 0x4c`.
    ShellExtent0x4c,
    /// Shell-pair scale descriptor, passed as visible arg4 `object + 0x140`.
    ShellScale0x140,
    /// BO-correction atom-pair scale slot, passed as `object + 0x350`.
    AtomBocorr0x350,
    /// Onsite-FX rank-4 tensor slot, passed as `object + 0x1a0`.
    OnsiteFx0x1a0,
    /// Onsite-RI rank-4 tensor slot, passed as `object + 0x290`.
    OnsiteRi0x290,
}

/// Recovered source-setup operation kind before the Hadamard clusters run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockSourceSetupKind {
    BlasDsymm,
    BlasDaxpy,
    OnsiteFxSymv,
    ElementwiseProduct,
    BlasDgemm,
    OutlinedWorker,
}

/// Hidden stack argument captured from a reviewed x64 source-setup call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockRecoveredStackArg {
    pub offset: &'static str,
    pub value: &'static str,
}

/// Reviewed source-setup event from the finite x64 `get_kfock` branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockSourceSetupEvent {
    pub line: usize,
    pub kind: GxtbKfockSourceSetupKind,
    pub descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub hidden_stack_args: &'static [GxtbKfockRecoveredStackArg],
    pub literal_selectors: &'static [&'static str],
}

/// Role class for one hidden serial argument passed to `fcn.08016cf2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockOutlinedWorkerHiddenStackRoleKind {
    /// Source descriptors consumed by the worker body.
    FanIn,
    /// The `var_798h._4_4_` loop-index slot.
    LoopIndex,
    /// The `var_878h` scalar selector/scale slot.
    Scale,
    /// Destination or destination-adjacent descriptor passed back to the worker.
    Output,
}

/// Typed view of the hidden serial stack contract at x64 `get_kfock` line 2541.
///
/// This is a lossless descriptor-level wrapper over `GxtbKfockSourceSetupEvent`
/// hidden args. It deliberately stops before naming `Var720`/`Var760`/`Var728`
/// as BO, onsite-RI, or onsite-FX terms; that mapping requires the worker-body
/// source slices and molecule-level parity fixtures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerHiddenStackRole {
    pub label: &'static str,
    pub kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind,
    pub descriptor: GxtbKfockRecoveredDescriptor,
    pub stack_arg: GxtbKfockRecoveredStackArg,
}

/// Entry-prologue load recovered from the x64 `fcn.08016cf2` body.
///
/// These records map the caller descriptors to the first callee-visible
/// register/local-stack loads. They are still mechanical decompile metadata:
/// `Var728` is present in the caller hidden stack contract, but no reviewed
/// entry-prologue load has been recovered for it yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerEntryLoadRole {
    pub label: &'static str,
    pub descriptor: Option<GxtbKfockRecoveredDescriptor>,
    pub source_expression: &'static str,
    pub loaded_value: &'static str,
    pub local_stack_slot: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Typed hidden descriptor fan-in/fan-out for the `fcn.08016cf2` source worker.
///
/// The offsets are recovered from x64 `get_kfock` line 2541. This contract is
/// intentionally descriptor-level only; the numerical worker body still needs a
/// dedicated slice before these outputs can be assigned chemistry labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerFlow {
    pub line: usize,
    pub inputs: &'static [GxtbKfockRecoveredDescriptor],
    pub loop_index: GxtbKfockRecoveredDescriptor,
    pub scale: GxtbKfockRecoveredDescriptor,
    pub outputs: &'static [GxtbKfockRecoveredDescriptor],
}

/// Reviewed call boundary for the second x64 `get_kfock` outlined worker.
///
/// `fcn.0801667b` is reached after the cluster-3 Hadamard block and the
/// line-3297 scatter index update. Only the caller contract is recovered here:
/// the scalar vector-state arguments remain raw decompiler labels until the
/// worker body is sliced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockPostCluster3WorkerCallContract {
    pub worker: &'static str,
    pub serial_line: usize,
    pub fork_line: usize,
    pub fork_arg_count: usize,
    pub serial_descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub fork_descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub serial_scalar_args: &'static [&'static str],
    pub loop_index_slot: &'static str,
    pub post_call_loop_increment: &'static str,
    pub fork_hidden_stack_args: &'static [GxtbKfockRecoveredStackArg],
}

/// Scale factors recovered from x64 `fcn.0801667b` body lines
/// `0x1bc4632..0x1bc4646`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockPostCluster3WorkerScales {
    /// Scalar diagonal update factor loaded from `-0xc00(%rbp)`.
    pub diagonal: Real,
    /// Scalar symmetric-pair update factor loaded from `-0xc08(%rbp)`.
    pub symmetric_pair: Real,
    /// Vector path uses `+0.25 * scale`, then flips the sign with `vxorpd`.
    pub vector_pair_pre_sign: Real,
}

/// Rust-like semantic operation recovered from the x64 `fcn.08016cf2` worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerSemanticOperation {
    pub name: &'static str,
    pub rust_expression: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered operand role for one scalar source-input field in `fcn.08016cf2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerSourceOperandRole {
    pub branch: GxtbKfockOutlinedWorkerTailBranch,
    pub field: &'static str,
    pub operand_expression: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered source-base role for one `fcn.08016cf2` scalar operand.
///
/// This is the next layer below the operand expressions: it records which
/// pre-loop local stack slot/expression feeds the register used by the scalar
/// source loop. These base roles are still worker plumbing for the SI
/// Eqs. 150-156 dense MFX/OFX full-Fock boundary, not BO/onsite-RI/onsite-FX
/// chemistry labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerSourceBaseRole {
    pub branch: GxtbKfockOutlinedWorkerTailBranch,
    pub field: &'static str,
    pub base_register: &'static str,
    pub base_expression: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered seed expression for one source-base local slot in `fcn.08016cf2`.
///
/// This connects the source-base slots below to the hidden fan-in descriptors
/// proven by the x64 entry/seed block. It is still only source-vector plumbing
/// underneath the SI Eqs. 150-156 dense exchange Fock equations; BO/onsite-RI/
/// onsite-FX chemistry labels stay unresolved until their own slice proves
/// descriptor ancestry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerSourceBaseSeedRole {
    pub local_stack_slot: &'static str,
    pub seed_expression: &'static str,
    pub source_descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub evidence_addresses: &'static [&'static str],
}

/// Descriptor ancestry for one recovered `fcn.08016cf2` source-view field.
///
/// This is the source-view planning layer underneath the dense MFX/OFX Fock
/// equations in SI Eqs. 150-156. It merges the recovered operand offset rule,
/// source-base stack slot, and seed descriptor ancestry so value producers can
/// be wired without guessing final BO, onsite-RI, onsite-FX, or MFX labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
    pub branch: GxtbKfockOutlinedWorkerTailBranch,
    pub field: &'static str,
    pub local_stack_slot: &'static str,
    pub base_expression: &'static str,
    pub source_descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub value_offset_rule: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered local-stack slot role feeding the `fcn.08016cf2` tail store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerTailSlotRole {
    pub role: &'static str,
    pub local_stack_slot: &'static str,
    pub register: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered seed expression for one `fcn.08016cf2` tail slot.
///
/// These records stop at descriptor ancestry proved by the x64 seed block. The
/// weight-base slots remain intentionally descriptor-free until the mixed
/// pointer arithmetic is reduced; `Var728` is not a proven tail seed source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerTailSlotSeedRole {
    pub role: &'static str,
    pub local_stack_slot: &'static str,
    pub source_expression: &'static str,
    pub source_descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered branch selected by `fcn.08016cf2` tail index comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockOutlinedWorkerTailBranch {
    SameIndex,
    OffDiagonal,
}

/// Raw recovered tail indices before x64 addressing offsets are applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerTailIndexInput {
    pub primary_register_index: usize,
    pub diagonal_compare_index: usize,
    pub mirror_cursor_index: usize,
}

/// Bounds for replaying the recovered nested tail-index loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerTailLoopInput {
    pub slot_count: usize,
    pub mirror_cursor_start: usize,
}

/// Rust slice indices selected by the recovered `fcn.08016cf2` tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerTailIndices {
    pub branch: GxtbKfockOutlinedWorkerTailBranch,
    pub primary_output_index: usize,
    pub mirror_output_index: Option<usize>,
}

/// One raw/transformed slot from the recovered tail-index loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerTailLoopSlot {
    pub raw: GxtbKfockOutlinedWorkerTailIndexInput,
    pub indices: GxtbKfockOutlinedWorkerTailIndices,
}

/// Explicit indices for the recovered `fcn.08016cf2` tail weight operands.
///
/// `primary_weight_cursor_index` is the element-normalized `%r9` cursor loaded
/// with `(%r9)`. `primary_register_index` is the raw `%rcx` value used by the
/// diagonal branch `0x8(%rsi,%rcx,8)`. `mirror_weight_index` is the
/// element-normalized `%r10` component used by the off-diagonal branch
/// `0x8(%rsi,%r10)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockOutlinedWorkerTailWeightIndexInput {
    pub primary_weight_cursor_index: usize,
    pub primary_register_index: usize,
    pub mirror_weight_index: usize,
}

/// Explicit tail weight views for the recovered `fcn.08016cf2` store block.
#[derive(Debug, Clone)]
pub struct GxtbKfockOutlinedWorkerTailWeightViews<'a> {
    pub primary_weight: ArrayView1<'a, Real>,
    pub diagonal_secondary_weight: ArrayView1<'a, Real>,
    pub mirror_weight: ArrayView1<'a, Real>,
}

/// Scalar weights selected for one recovered `fcn.08016cf2` tail slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockOutlinedWorkerTailWeights {
    pub primary_weight: Real,
    pub diagonal_secondary_weight: Real,
    pub mirror_weight: Real,
}

/// Scalar store result from the recovered `fcn.08016cf2` tail.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockOutlinedWorkerStoreResult {
    pub primary: Real,
    pub mirror: Option<Real>,
}

/// Scalar accumulator state from the recovered `fcn.08016cf2` inner loops.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockOutlinedWorkerAccumulatorResult {
    pub main: Real,
    pub secondary: Real,
}

/// Recovered scalar sources feeding one same-index `fcn.08016cf2` slot.
///
/// These fields name the arithmetic at x64 `0x1bc55f0..0x1bc563e` without
/// assigning final chemistry labels to the source descriptors. The companion
/// reducer returns the main term consumed by the negative accumulator and the
/// secondary term consumed only by the diagonal/same-index path.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GxtbKfockOutlinedWorkerSameIndexSourceInput {
    pub primary_source: Real,
    pub primary_weight: Real,
    pub left_column_scale: Real,
    pub left_source: Real,
    pub right_column_scale: Real,
    pub right_source: Real,
    pub quadratic_column_scale: Real,
    pub quadratic_source: Real,
    pub diagonal_source: Real,
    pub secondary_source: Real,
    pub curvature_scale: Real,
}

/// Recovered scalar sources feeding one off-diagonal `fcn.08016cf2` slot.
///
/// The x64 loop at `0x1bc5a10..0x1bc5a4b` forms a linear source sum, adds the
/// scaled quadratic/diagonal source, then feeds the result to the negative main
/// accumulator. Descriptor ownership stays explicit at the caller.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
    pub left_column_scale: Real,
    pub left_source: Real,
    pub right_column_scale: Real,
    pub right_source: Real,
    pub mixed_source: Real,
    pub mixed_weight: Real,
    pub quadratic_column_scale: Real,
    pub quadratic_source: Real,
    pub diagonal_source: Real,
    pub curvature_scale: Real,
}

/// Source views feeding the same-index `fcn.08016cf2` scalar loop.
///
/// The x64 operands at `0x1bc55f0..0x1bc562a` use zero-offset loads for
/// `primary_source`, `left_source`, `right_source`, and `quadratic_source`, but
/// use `0x8(...)` loads for `primary_weight`, `diagonal_source`, and
/// `secondary_source`. This view boundary encodes those fixed element `+1`
/// offsets without assigning final BO/onsite-RI/onsite-FX chemistry labels.
#[derive(Debug, Clone)]
pub struct GxtbKfockOutlinedWorkerSameIndexSourceViews<'a> {
    pub source_count: usize,
    pub primary_source: ArrayView1<'a, Real>,
    pub primary_weight: ArrayView1<'a, Real>,
    pub left_column_scale: Real,
    pub left_source: ArrayView1<'a, Real>,
    pub right_column_scale: Real,
    pub right_source: ArrayView1<'a, Real>,
    pub quadratic_column_scale: Real,
    pub quadratic_source: ArrayView1<'a, Real>,
    pub diagonal_source: ArrayView1<'a, Real>,
    pub secondary_source: ArrayView1<'a, Real>,
    pub curvature_scale: Real,
}

/// Source views feeding the off-diagonal `fcn.08016cf2` scalar loop.
///
/// The x64 operands at `0x1bc5a10..0x1bc5a3f` use zero-offset loads for
/// `left_source`, `right_source`, `mixed_weight`, and `quadratic_source`, but
/// use `0x8(...)` loads for `mixed_source` and `diagonal_source`.
#[derive(Debug, Clone)]
pub struct GxtbKfockOutlinedWorkerOffdiagonalSourceViews<'a> {
    pub source_count: usize,
    pub left_column_scale: Real,
    pub left_source: ArrayView1<'a, Real>,
    pub right_column_scale: Real,
    pub right_source: ArrayView1<'a, Real>,
    pub mixed_source: ArrayView1<'a, Real>,
    pub mixed_weight: ArrayView1<'a, Real>,
    pub quadratic_column_scale: Real,
    pub quadratic_source: ArrayView1<'a, Real>,
    pub diagonal_source: ArrayView1<'a, Real>,
    pub curvature_scale: Real,
}

/// Recovered main/secondary source terms before accumulator weights are applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockOutlinedWorkerSourceTerms {
    pub main: Real,
    pub secondary: Real,
}

/// Result from applying one same-index `fcn.08016cf2` source slice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockOutlinedWorkerSameIndexSourceSliceResult {
    pub tail_indices: GxtbKfockOutlinedWorkerTailIndices,
    pub accumulators: GxtbKfockOutlinedWorkerAccumulatorResult,
}

/// Result from applying one off-diagonal `fcn.08016cf2` source slice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockOutlinedWorkerOffdiagonalSourceSliceResult {
    pub tail_indices: GxtbKfockOutlinedWorkerTailIndices,
    pub main_accumulator: Real,
}

/// Caller-expanded data for one same-index `fcn.08016cf2` source slot.
#[derive(Debug, Clone, Copy)]
pub struct GxtbKfockOutlinedWorkerSameIndexExpandedSlot<'a> {
    pub source_inputs: &'a [GxtbKfockOutlinedWorkerSameIndexSourceInput],
    pub primary_weight: Real,
    pub diagonal_secondary_weight: Real,
    pub main_accumulator: Real,
    pub secondary_accumulator: Real,
    pub main_weight: Real,
    pub secondary_weight: Real,
}

/// Caller-expanded data for one off-diagonal `fcn.08016cf2` source slot.
#[derive(Debug, Clone, Copy)]
pub struct GxtbKfockOutlinedWorkerOffdiagonalExpandedSlot<'a> {
    pub source_inputs: &'a [GxtbKfockOutlinedWorkerOffdiagonalSourceInput],
    pub primary_weight: Real,
    pub mirror_weight: Real,
    pub main_accumulator: Real,
    pub main_weight: Real,
}

/// Branch-specific caller-expanded source slot in recovered tail-loop order.
#[derive(Debug, Clone, Copy)]
pub enum GxtbKfockOutlinedWorkerExpandedSlot<'a> {
    SameIndex(GxtbKfockOutlinedWorkerSameIndexExpandedSlot<'a>),
    OffDiagonal(GxtbKfockOutlinedWorkerOffdiagonalExpandedSlot<'a>),
}

/// View-backed data for one same-index `fcn.08016cf2` source slot.
///
/// This is decompiled worker plumbing below the dense MFX/OFX full-Fock
/// boundary in SI Eqs. 150-156. It recovers how the binary reads source vectors
/// and tail weights before a diagonal writeback; it is not a standalone paper
/// equation and does not assign BO, onsite-RI, onsite-FX, or final MFX labels.
#[derive(Debug, Clone)]
pub struct GxtbKfockOutlinedWorkerSameIndexSourceViewSlot<'a> {
    pub source_views: GxtbKfockOutlinedWorkerSameIndexSourceViews<'a>,
    pub tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput,
    pub main_accumulator: Real,
    pub secondary_accumulator: Real,
    pub main_weight: Real,
    pub secondary_weight: Real,
}

/// View-backed data for one off-diagonal `fcn.08016cf2` source slot.
///
/// This mirrors the off-diagonal branch of the same SI Eqs. 150-156 dense-Fock
/// worker plumbing: source vectors and the mirror-tail weight are recovered
/// from x64 addressing, while descriptor backing and chemistry ownership remain
/// caller-owned until the surrounding `get_kfock` source producers are mapped.
#[derive(Debug, Clone)]
pub struct GxtbKfockOutlinedWorkerOffdiagonalSourceViewSlot<'a> {
    pub source_views: GxtbKfockOutlinedWorkerOffdiagonalSourceViews<'a>,
    pub tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput,
    pub main_accumulator: Real,
    pub main_weight: Real,
}

/// Branch-specific view-backed source slot in recovered tail-loop order.
#[derive(Debug, Clone)]
pub enum GxtbKfockOutlinedWorkerSourceViewSlot<'a> {
    SameIndex(GxtbKfockOutlinedWorkerSameIndexSourceViewSlot<'a>),
    OffDiagonal(GxtbKfockOutlinedWorkerOffdiagonalSourceViewSlot<'a>),
}

/// Result from one expanded source slot in recovered tail-loop order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockOutlinedWorkerExpandedSlotResult {
    pub tail_indices: GxtbKfockOutlinedWorkerTailIndices,
    pub main_accumulator: Real,
    pub secondary_accumulator: Option<Real>,
}

const GXTB_KFOCK_OUTLINED_WORKER_FLOW: GxtbKfockOutlinedWorkerFlow = GxtbKfockOutlinedWorkerFlow {
    line: 2541,
    inputs: &[
        GxtbKfockRecoveredDescriptor::Var760,
        GxtbKfockRecoveredDescriptor::IStack800,
        GxtbKfockRecoveredDescriptor::IStack860,
        GxtbKfockRecoveredDescriptor::IStack8c0,
    ],
    loop_index: GxtbKfockRecoveredDescriptor::Var798,
    scale: GxtbKfockRecoveredDescriptor::Var878,
    outputs: &[
        GxtbKfockRecoveredDescriptor::Var720,
        GxtbKfockRecoveredDescriptor::Var760,
        GxtbKfockRecoveredDescriptor::Var728,
    ],
};

const GXTB_KFOCK_OUTLINED_WORKER_SERIAL_HIDDEN_STACK_ROLES:
    [GxtbKfockOutlinedWorkerHiddenStackRole; 9] = [
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "fan_in_var_760",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
        descriptor: GxtbKfockRecoveredDescriptor::Var760,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x50",
            value: "&var_760h",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "fan_in_i_stack_800",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
        descriptor: GxtbKfockRecoveredDescriptor::IStack800,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x48",
            value: "&iStack_800",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "fan_in_i_stack_860",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
        descriptor: GxtbKfockRecoveredDescriptor::IStack860,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x40",
            value: "&iStack_860",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "fan_in_i_stack_8c0",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
        descriptor: GxtbKfockRecoveredDescriptor::IStack8c0,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x38",
            value: "&iStack_8c0",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "loop_index_var_798",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::LoopIndex,
        descriptor: GxtbKfockRecoveredDescriptor::Var798,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x30",
            value: "(int64_t)&var_798h + 4",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "scale_var_878",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::Scale,
        descriptor: GxtbKfockRecoveredDescriptor::Var878,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x28",
            value: "&var_878h",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "output_var_720",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::Output,
        descriptor: GxtbKfockRecoveredDescriptor::Var720,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x20",
            value: "&var_720h",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "output_var_760",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::Output,
        descriptor: GxtbKfockRecoveredDescriptor::Var760,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x18",
            value: "&var_760h",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "output_var_728",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::Output,
        descriptor: GxtbKfockRecoveredDescriptor::Var728,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x10",
            value: "&var_728h",
        },
    },
];

const GXTB_KFOCK_OUTLINED_WORKER_ENTRY_LOAD_ROLES: [GxtbKfockOutlinedWorkerEntryLoadRole; 13] = [
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "explicit_loop_var_798",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var798),
        source_expression: "%rdi",
        loaded_value: "i32 *(%rdi)",
        local_stack_slot: "none",
        evidence_addresses: &["0x1bc4c9d"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "explicit_var_4b0",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var4B0),
        source_expression: "%rdx",
        loaded_value: "%r13 = *(%rdx)",
        local_stack_slot: "none",
        evidence_addresses: &["0x1bc4c34"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "explicit_var_4b8",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var4B8),
        source_expression: "%rcx",
        loaded_value: "%r12 = *(%rcx)",
        local_stack_slot: "none",
        evidence_addresses: &["0x1bc4ca3"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "explicit_i_stack_d0",
        descriptor: Some(GxtbKfockRecoveredDescriptor::IStackD0),
        source_expression: "%r8",
        loaded_value: "%r8 = *(%r8)",
        local_stack_slot: "none",
        evidence_addresses: &["0x1bc4c3b"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "explicit_var_4a8",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var4A8),
        source_expression: "%r9",
        loaded_value: "%r14 = *(%r9)",
        local_stack_slot: "none",
        evidence_addresses: &["0x1bc4ca0"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_fan_in_var_760",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var760),
        source_expression: "0x10(%rbx)",
        loaded_value: "%rax",
        local_stack_slot: "-0xb58",
        evidence_addresses: &["0x1bc4c37", "0x1bc4c53"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_fan_in_i_stack_800",
        descriptor: Some(GxtbKfockRecoveredDescriptor::IStack800),
        source_expression: "0x18(%rbx)",
        loaded_value: "%r10",
        local_stack_slot: "-0xb48",
        evidence_addresses: &["0x1bc4c13", "0x1bc4c1e"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_fan_in_i_stack_860",
        descriptor: Some(GxtbKfockRecoveredDescriptor::IStack860),
        source_expression: "0x20(%rbx)",
        loaded_value: "%r11",
        local_stack_slot: "-0xb50",
        evidence_addresses: &["0x1bc4c0f", "0x1bc4c17"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_fan_in_i_stack_8c0",
        descriptor: Some(GxtbKfockRecoveredDescriptor::IStack8c0),
        source_expression: "0x28(%rbx)",
        loaded_value: "%r15",
        local_stack_slot: "-0xb40",
        evidence_addresses: &["0x1bc4c5a", "0x1bc4c79"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_loop_index_var_798",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var798),
        source_expression: "0x30(%rbx)",
        loaded_value: "i64 *(%r11)",
        local_stack_slot: "-0xb78",
        evidence_addresses: &["0x1bc4c25", "0x1bc4c62", "0x1bc4c87"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_scale_var_878",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var878),
        source_expression: "0x38(%rbx)",
        loaded_value: "f64 *(%r10)",
        local_stack_slot: "-0xb80",
        evidence_addresses: &["0x1bc4c29", "0x1bc4c69", "0x1bc4c95"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_output_var_720",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var720),
        source_expression: "0x40(%rbx)",
        loaded_value: "%r14",
        local_stack_slot: "-0xb68",
        evidence_addresses: &["0x1bc4c5e", "0x1bc4c80"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_output_var_760",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var760),
        source_expression: "0x48(%rbx)",
        loaded_value: "%rax",
        local_stack_slot: "-0xb70",
        evidence_addresses: &["0x1bc4c65", "0x1bc4c8e"],
    },
];

const GXTB_KFOCK_POST_CLUSTER3_WORKER_CALL: GxtbKfockPostCluster3WorkerCallContract =
    GxtbKfockPostCluster3WorkerCallContract {
        worker: "fcn.0801667b",
        serial_line: 3309,
        fork_line: 3317,
        fork_arg_count: 4,
        serial_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var798,
            GxtbKfockRecoveredDescriptor::Var4B8,
            GxtbKfockRecoveredDescriptor::IStackD0,
            GxtbKfockRecoveredDescriptor::Var798,
        ],
        fork_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var4B8,
            GxtbKfockRecoveredDescriptor::IStackD0,
            GxtbKfockRecoveredDescriptor::Var878,
        ],
        serial_scalar_args: &["auVar69._0_8_", "auVar70._0_8_"],
        loop_index_slot: "(int64_t)&var_798h + 4",
        post_call_loop_increment: "var_798h._4_4_ = var_798h._4_4_ + 1",
        fork_hidden_stack_args: &[GxtbKfockRecoveredStackArg {
            offset: "-0x10",
            value: "(int64_t)&var_798h + 4",
        }],
    };

const GXTB_KFOCK_OUTLINED_WORKER_SEMANTIC_OPERATIONS:
    [GxtbKfockOutlinedWorkerSemanticOperation; 4] =
    [
        GxtbKfockOutlinedWorkerSemanticOperation {
            name: "outlined_worker_same_index_accumulators",
            rust_expression: "secondary_accumulator = secondary_term.mul_add(secondary_weight, secondary_accumulator); main_accumulator = (-main_term).mul_add(main_weight, main_accumulator);",
            evidence_addresses: &["0x1bc5638", "0x1bc563e"],
        },
        GxtbKfockOutlinedWorkerSemanticOperation {
            name: "outlined_worker_offdiagonal_main_accumulator",
            rust_expression: "main_accumulator = (-main_term).mul_add(main_weight, main_accumulator);",
            evidence_addresses: &["0x1bc5a10", "0x1bc5a17", "0x1bc5a3f", "0x1bc5a4b"],
        },
        GxtbKfockOutlinedWorkerSemanticOperation {
            name: "outlined_worker_diagonal_store",
            rust_expression: "primary = secondary_accumulator.mul_add(diagonal_secondary_weight, primary + primary_weight * main_accumulator);",
            evidence_addresses: &["0x1bc64f3", "0x1bc6504", "0x1bc650b", "0x1bc6512"],
        },
        GxtbKfockOutlinedWorkerSemanticOperation {
            name: "outlined_worker_offdiagonal_store",
            rust_expression: "primary = primary + primary_weight * main_accumulator; mirror = main_accumulator.mul_add(mirror_weight, mirror);",
            evidence_addresses: &[
                "0x1bc64f3",
                "0x1bc6526",
                "0x1bc652d",
                "0x1bc6534",
                "0x1bc653b",
                "0x1bc6540",
            ],
        },
    ];

const GXTB_KFOCK_OUTLINED_WORKER_SOURCE_OPERAND_ROLES: [GxtbKfockOutlinedWorkerSourceOperandRole;
    21] = [
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_source",
        operand_expression: "(%r9,%rsi,8)",
        evidence_addresses: &["0x1bc55f0", "0x1bc55f6"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_weight",
        operand_expression: "0x8(%rdi,%rsi,8)",
        evidence_addresses: &["0x1bc55f6"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_column_scale",
        operand_expression: "%xmm3",
        evidence_addresses: &["0x1bc558d", "0x1bc560b"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_source",
        operand_expression: "(%r11,%rsi,8)",
        evidence_addresses: &["0x1bc5605", "0x1bc560b"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_column_scale",
        operand_expression: "%xmm15",
        evidence_addresses: &["0x1bc5583", "0x1bc5624"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_source",
        operand_expression: "(%r10,%rsi,8)",
        evidence_addresses: &["0x1bc5624"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_column_scale",
        operand_expression: "%xmm2",
        evidence_addresses: &["0x1bc5558", "0x1bc55fe"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_source",
        operand_expression: "(%r12,%rsi,8)",
        evidence_addresses: &["0x1bc55fe"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "diagonal_source",
        operand_expression: "0x8(%rdx)",
        evidence_addresses: &["0x1bc5611", "0x1bc5618", "0x1bc561e"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "secondary_source",
        operand_expression: "0x8(%r15,%rsi,8)",
        evidence_addresses: &["0x1bc562a"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "curvature_scale",
        operand_expression: "%xmm8",
        evidence_addresses: &["0x1bc561e", "0x1bc5632"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_column_scale",
        operand_expression: "%xmm1",
        evidence_addresses: &["0x1bc59a4", "0x1bc5a10"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_source",
        operand_expression: "(%r11,%rsi,8)",
        evidence_addresses: &["0x1bc5a10"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_column_scale",
        operand_expression: "%xmm2",
        evidence_addresses: &["0x1bc59ae", "0x1bc5a38"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_source",
        operand_expression: "(%r10,%rsi,8)",
        evidence_addresses: &["0x1bc5a38"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_source",
        operand_expression: "0x8(%r9,%rsi,8)",
        evidence_addresses: &["0x1bc5a1e", "0x1bc5a25"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_weight",
        operand_expression: "(%rdi,%rsi,8)",
        evidence_addresses: &["0x1bc5a25"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_column_scale",
        operand_expression: "%xmm0",
        evidence_addresses: &["0x1bc5979", "0x1bc5a17"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_source",
        operand_expression: "(%r12,%rsi,8)",
        evidence_addresses: &["0x1bc5a17"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "diagonal_source",
        operand_expression: "0x8(%r15)",
        evidence_addresses: &["0x1bc5a2c", "0x1bc5a32"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "curvature_scale",
        operand_expression: "%xmm8",
        evidence_addresses: &["0x1bc5a3f"],
    },
];

const GXTB_KFOCK_OUTLINED_WORKER_SOURCE_BASE_ROLES: [GxtbKfockOutlinedWorkerSourceBaseRole; 19] = [
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_source",
        base_register: "%r9",
        base_expression: "-0x930 + row offset",
        evidence_addresses: &["0x1bc559d", "0x1bc55a4", "0x1bc55f0"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_weight",
        base_register: "%rdi",
        base_expression: "-0x920 + column offset",
        evidence_addresses: &["0x1bc5564", "0x1bc5595", "0x1bc55f6"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_source",
        base_register: "%r11",
        base_expression: "-0x9c8",
        evidence_addresses: &["0x1bc55d6", "0x1bc5605"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_source",
        base_register: "%r10",
        base_expression: "-0x9b0",
        evidence_addresses: &["0x1bc55cf", "0x1bc5624"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_source",
        base_register: "%r12",
        base_expression: "-0x9d0",
        evidence_addresses: &["0x1bc55dd", "0x1bc55fe"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "diagonal_source",
        base_register: "%rdx",
        base_expression: "-0x900 + outer-source offset",
        evidence_addresses: &["0x1bc5551", "0x1bc5589", "0x1bc55cc", "0x1bc5611"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "secondary_source",
        base_register: "%r15",
        base_expression: "-0x928 + row offset",
        evidence_addresses: &["0x1bc556f", "0x1bc5599", "0x1bc562a"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_column_scale",
        base_register: "%xmm3",
        base_expression: "-0x910 outer-source scale * var_878",
        evidence_addresses: &["0x1bc5579", "0x1bc558d"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_column_scale",
        base_register: "%xmm15",
        base_expression: "-0x968 outer-source scale * var_878",
        evidence_addresses: &["0x1bc54b9", "0x1bc5583"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_column_scale",
        base_register: "%xmm2",
        base_expression: "-0x908 outer-source scale",
        evidence_addresses: &["0x1bc5543", "0x1bc5558"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_source",
        base_register: "%r11",
        base_expression: "-0x9c8",
        evidence_addresses: &["0x1bc59ed", "0x1bc5a10"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_source",
        base_register: "%r10",
        base_expression: "-0x9b0",
        evidence_addresses: &["0x1bc59e6", "0x1bc5a38"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_column_scale",
        base_register: "%xmm1",
        base_expression: "-0x910 outer-source scale * var_878",
        evidence_addresses: &["0x1bc5972", "0x1bc59a4"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_column_scale",
        base_register: "%xmm2",
        base_expression: "-0x968 outer-source scale * var_878",
        evidence_addresses: &["0x1bc54b9", "0x1bc59ae"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_source",
        base_register: "%r9",
        base_expression: "-0x920 + row offset",
        evidence_addresses: &["0x1bc5990", "0x1bc59b6", "0x1bc5a1e"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_weight",
        base_register: "%rdi",
        base_expression: "-0x930 + column offset",
        evidence_addresses: &["0x1bc599a", "0x1bc59ba", "0x1bc5a25"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_source",
        base_register: "%r12",
        base_expression: "-0x9d0",
        evidence_addresses: &["0x1bc59f4", "0x1bc5a17"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "diagonal_source",
        base_register: "%r15",
        base_expression: "-0x900 + outer-source offset",
        evidence_addresses: &["0x1bc5985", "0x1bc59aa", "0x1bc59ce", "0x1bc5a2c"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_column_scale",
        base_register: "%xmm0",
        base_expression: "-0x908 outer-source scale",
        evidence_addresses: &["0x1bc5964", "0x1bc5979"],
    },
];

const GXTB_KFOCK_OUTLINED_WORKER_SOURCE_BASE_SEED_ROLES:
    [GxtbKfockOutlinedWorkerSourceBaseSeedRole; 6] = [
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x9c8",
        seed_expression: "iStack_8c0 data base (-0xba0) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        evidence_addresses: &[
            "0x1bc4ecf",
            "0x1bc4ee7",
            "0x1bc4f5b",
            "0x1bc52c3",
            "0x1bc52e1",
            "0x1bc52e5",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x9b0",
        seed_expression: "iStack_800 data base (-0xb98) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        evidence_addresses: &[
            "0x1bc4ee0",
            "0x1bc4f35",
            "0x1bc4f7e",
            "0x1bc52a4",
            "0x1bc52d1",
            "0x1bc52ef",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x9d0",
        seed_expression: "iStack_860 data base (-0xb90) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        evidence_addresses: &[
            "0x1bc4ed9",
            "0x1bc4f20",
            "0x1bc4f38",
            "0x1bc5337",
            "0x1bc534f",
            "0x1bc5353",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x908",
        seed_expression: "iStack_860 data base (-0xb90) + outer-source offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        evidence_addresses: &["0x1bc5337", "0x1bc535a", "0x1bc535e"],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x968",
        seed_expression: "iStack_8c0 data base (-0xba0) + outer-source offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        evidence_addresses: &["0x1bc52c3", "0x1bc5365", "0x1bc537b"],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x910",
        seed_expression: "iStack_800 data base (-0xb98) + outer-source offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        evidence_addresses: &["0x1bc52a4", "0x1bc5382", "0x1bc538d"],
    },
];

const GXTB_KFOCK_OUTLINED_WORKER_MIXED_SOURCE_BASE_SEED_ROLES:
    [GxtbKfockOutlinedWorkerSourceBaseSeedRole; 4] = [
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x930",
        seed_expression:
            "var_4a8 current base (-0xc30) + var_4a8 outer-source stride (-0x8e8) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::Var4A8],
        evidence_addresses: &[
            "0x1bc4ca0",
            "0x1bc4d92",
            "0x1bc4dae",
            "0x1bc53be",
            "0x1bc53ff",
            "0x1bc5406",
            "0x1bc5440",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x920",
        seed_expression:
            "iStack_d0 mixed source base (-0xc18) + iStack_d0 outer-source stride (-0x8f0) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &[
            "0x1bc4c3b",
            "0x1bc4e1a",
            "0x1bc4f19",
            "0x1bc4f2a",
            "0x1bc5098",
            "0x1bc541c",
            "0x1bc5452",
            "0x1bc546b",
            "0x1bc5470",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x928",
        seed_expression:
            "var_720/var_760 mixed base (-0xbb8) + var_760 outer-source stride (-0x8e0) + row offset",
        source_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        evidence_addresses: &[
            "0x1bc4c80",
            "0x1bc4c8e",
            "0x1bc4e21",
            "0x1bc4e5d",
            "0x1bc4e98",
            "0x1bc4e9b",
            "0x1bc4e9f",
            "0x1bc50a6",
            "0x1bc50c2",
            "0x1bc5369",
            "0x1bc5377",
            "0x1bc5394",
            "0x1bc5477",
            "0x1bc547b",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x900",
        seed_expression:
            "var_720/var_760 mixed base (-0xbb8) + var_760 row stride (-0x8e0) + outer-source offset",
        source_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        evidence_addresses: &[
            "0x1bc4c80",
            "0x1bc4c8e",
            "0x1bc4e21",
            "0x1bc4e5d",
            "0x1bc4e98",
            "0x1bc4e9b",
            "0x1bc4e9f",
            "0x1bc50a6",
            "0x1bc50c2",
            "0x1bc5369",
            "0x1bc5373",
            "0x1bc5394",
            "0x1bc53b0",
            "0x1bc53b4",
            "0x1bc53b7",
        ],
    },
];

const GXTB_KFOCK_OUTLINED_WORKER_SOURCE_VIEW_DESCRIPTOR_ROLES:
    [GxtbKfockOutlinedWorkerSourceViewDescriptorRole; 19] = [
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_source",
        local_stack_slot: "-0x930",
        base_expression: "-0x930 + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::Var4A8],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc559d", "0x1bc55a4", "0x1bc55f0"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_weight",
        local_stack_slot: "-0x920",
        base_expression: "-0x920 + column offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc5564", "0x1bc5595", "0x1bc55f6"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_source",
        local_stack_slot: "-0x9c8",
        base_expression: "-0x9c8",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc55d6", "0x1bc5605"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_source",
        local_stack_slot: "-0x9b0",
        base_expression: "-0x9b0",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc55cf", "0x1bc5624"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_source",
        local_stack_slot: "-0x9d0",
        base_expression: "-0x9d0",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc55dd", "0x1bc55fe"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "diagonal_source",
        local_stack_slot: "-0x900",
        base_expression: "-0x900 + outer-source offset",
        source_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc5551", "0x1bc5589", "0x1bc55cc", "0x1bc5611"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "secondary_source",
        local_stack_slot: "-0x928",
        base_expression: "-0x928 + row offset",
        source_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc556f", "0x1bc5599", "0x1bc562a"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_column_scale",
        local_stack_slot: "-0x910",
        base_expression: "-0x910 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5579", "0x1bc558d"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_column_scale",
        local_stack_slot: "-0x968",
        base_expression: "-0x968 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc54b9", "0x1bc5583"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_column_scale",
        local_stack_slot: "-0x908",
        base_expression: "-0x908 outer-source scale",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5543", "0x1bc5558"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_source",
        local_stack_slot: "-0x9c8",
        base_expression: "-0x9c8",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc59ed", "0x1bc5a10"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_source",
        local_stack_slot: "-0x9b0",
        base_expression: "-0x9b0",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc59e6", "0x1bc5a38"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_column_scale",
        local_stack_slot: "-0x910",
        base_expression: "-0x910 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5972", "0x1bc59a4"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_column_scale",
        local_stack_slot: "-0x968",
        base_expression: "-0x968 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc54b9", "0x1bc59ae"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_source",
        local_stack_slot: "-0x920",
        base_expression: "-0x920 + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc5990", "0x1bc59b6", "0x1bc5a1e"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_weight",
        local_stack_slot: "-0x930",
        base_expression: "-0x930 + column offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::Var4A8],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc599a", "0x1bc59ba", "0x1bc5a25"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_source",
        local_stack_slot: "-0x9d0",
        base_expression: "-0x9d0",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc59f4", "0x1bc5a17"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "diagonal_source",
        local_stack_slot: "-0x900",
        base_expression: "-0x900 + outer-source offset",
        source_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc5985", "0x1bc59aa", "0x1bc59ce", "0x1bc5a2c"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_column_scale",
        local_stack_slot: "-0x908",
        base_expression: "-0x908 outer-source scale",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5964", "0x1bc5979"],
    },
];

const GXTB_KFOCK_OUTLINED_WORKER_TAIL_SLOT_ROLES: [GxtbKfockOutlinedWorkerTailSlotRole; 7] = [
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "mirror_output_cursor",
        local_stack_slot: "-0xa50",
        register: "%r14",
        evidence_addresses: &["0x1bc64c2", "0x1bc653b", "0x1bc6540"],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "primary_weight_cursor",
        local_stack_slot: "-0xa38",
        register: "%r9",
        evidence_addresses: &["0x1bc64d7", "0x1bc64f3"],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "diagonal_compare_index",
        local_stack_slot: "-0xa08",
        register: "%rdi",
        evidence_addresses: &["0x1bc64de", "0x1bc64f8"],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "primary_output_base",
        local_stack_slot: "-0xa30",
        register: "%r8",
        evidence_addresses: &[
            "0x1bc64e5",
            "0x1bc6504",
            "0x1bc6512",
            "0x1bc6526",
            "0x1bc652d",
        ],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "primary_index",
        local_stack_slot: "-0xa00",
        register: "%rcx",
        evidence_addresses: &["0x1bc64ec", "0x1bc64f8", "0x1bc6504"],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "diagonal_secondary_weight_base",
        local_stack_slot: "-0xa60",
        register: "%rsi",
        evidence_addresses: &["0x1bc64fd", "0x1bc650b"],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "mirror_weight_base",
        local_stack_slot: "-0xa58",
        register: "%rsi",
        evidence_addresses: &["0x1bc651b", "0x1bc6534"],
    },
];

const GXTB_KFOCK_OUTLINED_WORKER_TAIL_SLOT_SEED_ROLES: [GxtbKfockOutlinedWorkerTailSlotSeedRole;
    7] = [
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "primary_output_base",
        local_stack_slot: "-0xa30",
        source_expression: "iStack_d0 current base (-0xb20) + shell index * 8",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &["0x1bc5103", "0x1bc5121", "0x1bc513e"],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "mirror_output_cursor",
        local_stack_slot: "-0xa50",
        source_expression: "primary_output_base + 8",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &["0x1bc5179", "0x1bc5207", "0x1bc521f"],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "diagonal_secondary_weight_base",
        local_stack_slot: "-0xa60",
        source_expression: "iStack_d0 secondary base (-0xb18) + shell index stride",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &["0x1bc5017", "0x1bc5172", "0x1bc5228"],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "primary_weight_cursor",
        local_stack_slot: "-0xa38",
        source_expression: "iStack_d0 mixed weight base 0x8 + -0xab8 + row/column offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &[
            "0x1bc4e1a",
            "0x1bc4f51",
            "0x1bc5164",
            "0x1bc521a",
            "0x1bc53d7",
        ],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "diagonal_compare_index",
        local_stack_slot: "-0xa08",
        source_expression: "current inner primary loop index",
        source_descriptors: &[],
        evidence_addresses: &["0x1bc51fe", "0x1bc53de"],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "primary_index",
        local_stack_slot: "-0xa00",
        source_expression: "current outer primary loop index",
        source_descriptors: &[],
        evidence_addresses: &["0x1bc53e9"],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "mirror_weight_base",
        local_stack_slot: "-0xa58",
        source_expression: "iStack_d0 mirror weight base (-0xab0) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &[
            "0x1bc4e1a",
            "0x1bc510a",
            "0x1bc5145",
            "0x1bc51f5",
            "0x1bc5231",
        ],
    },
];

const GXTB_KFOCK_SOURCE_SETUP_EVENTS: [GxtbKfockSourceSetupEvent; 12] = [
    GxtbKfockSourceSetupEvent {
        line: 1468,
        kind: GxtbKfockSourceSetupKind::BlasDsymm,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::Var4A0,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::VarC80,
        ],
        hidden_stack_args: &[GxtbKfockRecoveredStackArg {
            offset: "-0x10",
            value: "0",
        }],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 1529,
        kind: GxtbKfockSourceSetupKind::OnsiteFxSymv,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack520,
            GxtbKfockRecoveredDescriptor::IStack800,
        ],
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "iVar47",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "&iStack_800",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "&iStack_520",
            },
        ],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 1582,
        kind: GxtbKfockSourceSetupKind::OnsiteFxSymv,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack580,
            GxtbKfockRecoveredDescriptor::IStack860,
        ],
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "iVar47",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "&iStack_860",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "&iStack_580",
            },
        ],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 2084,
        kind: GxtbKfockSourceSetupKind::ElementwiseProduct,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack920,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        hidden_stack_args: &[],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 2254,
        kind: GxtbKfockSourceSetupKind::ElementwiseProduct,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack920,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        hidden_stack_args: &[],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 2505,
        kind: GxtbKfockSourceSetupKind::OnsiteFxSymv,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack5e0,
            GxtbKfockRecoveredDescriptor::IStack8c0,
        ],
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "iStack_d0 + 0x1a0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "&iStack_8c0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "&iStack_5e0",
            },
        ],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 2524,
        kind: GxtbKfockSourceSetupKind::BlasDgemm,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStackC20,
            GxtbKfockRecoveredDescriptor::Var760,
        ],
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "0",
            },
        ],
        literal_selectors: &["obj.__NLITPACK_0.0.3.a"],
    },
    GxtbKfockSourceSetupEvent {
        line: 2541,
        kind: GxtbKfockSourceSetupKind::OutlinedWorker,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack800,
            GxtbKfockRecoveredDescriptor::IStack860,
            GxtbKfockRecoveredDescriptor::IStack8c0,
            GxtbKfockRecoveredDescriptor::IStackD0,
            GxtbKfockRecoveredDescriptor::Var4A8,
            GxtbKfockRecoveredDescriptor::Var4B0,
            GxtbKfockRecoveredDescriptor::Var4B8,
            GxtbKfockRecoveredDescriptor::Var720,
            GxtbKfockRecoveredDescriptor::Var728,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var798,
            GxtbKfockRecoveredDescriptor::Var878,
        ],
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x50",
                value: "&var_760h",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x48",
                value: "&iStack_800",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x40",
                value: "&iStack_860",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x38",
                value: "&iStack_8c0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x30",
                value: "(int64_t)&var_798h + 4",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x28",
                value: "&var_878h",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "&var_720h",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "&var_760h",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "&var_728h",
            },
        ],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 3211,
        kind: GxtbKfockSourceSetupKind::BlasDaxpy,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack520,
            GxtbKfockRecoveredDescriptor::IStack6b8,
            GxtbKfockRecoveredDescriptor::IStack700,
            GxtbKfockRecoveredDescriptor::Var6D0,
            GxtbKfockRecoveredDescriptor::Var6E0,
            GxtbKfockRecoveredDescriptor::Var6E8,
            GxtbKfockRecoveredDescriptor::Var6F0,
            GxtbKfockRecoveredDescriptor::Var6F8,
            GxtbKfockRecoveredDescriptor::Var708,
            GxtbKfockRecoveredDescriptor::Var710,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        hidden_stack_args: &[],
        literal_selectors: &["0x3fd0000000000000"],
    },
    GxtbKfockSourceSetupEvent {
        line: 3220,
        kind: GxtbKfockSourceSetupKind::BlasDsymm,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack920,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "obj.__NLITPACK_1.0.3.a",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "0",
            },
        ],
        literal_selectors: &["obj.__NLITPACK_0.0.3.a"],
    },
    GxtbKfockSourceSetupEvent {
        line: 3244,
        kind: GxtbKfockSourceSetupKind::BlasDgemm,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack980,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "obj.__NLITPACK_1.0.3.a",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "0",
            },
        ],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 3283,
        kind: GxtbKfockSourceSetupKind::BlasDaxpy,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack580,
            GxtbKfockRecoveredDescriptor::IStack628,
            GxtbKfockRecoveredDescriptor::IStack670,
            GxtbKfockRecoveredDescriptor::IStackD0,
            GxtbKfockRecoveredDescriptor::Var4A0,
            GxtbKfockRecoveredDescriptor::Var4B8,
        ],
        hidden_stack_args: &[],
        literal_selectors: &["0x3fe0000000000000"],
    },
];

/// Reviewed finite-branch source-setup events from x64 `get_kfock`.
pub fn gxtb_get_kfock_source_setup_events() -> &'static [GxtbKfockSourceSetupEvent] {
    &GXTB_KFOCK_SOURCE_SETUP_EVENTS
}

pub fn gxtb_get_kfock_outlined_worker_flow() -> &'static GxtbKfockOutlinedWorkerFlow {
    &GXTB_KFOCK_OUTLINED_WORKER_FLOW
}

/// Hidden serial-stack roles for the line-2541 `fcn.08016cf2` call.
pub fn gxtb_get_kfock_outlined_worker_serial_hidden_stack_roles(
) -> &'static [GxtbKfockOutlinedWorkerHiddenStackRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_SERIAL_HIDDEN_STACK_ROLES
}

/// Entry-prologue descriptor loads from the x64 `fcn.08016cf2` body.
pub fn gxtb_get_kfock_outlined_worker_entry_load_roles(
) -> &'static [GxtbKfockOutlinedWorkerEntryLoadRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_ENTRY_LOAD_ROLES
}

/// Caller contract for x64 `get_kfock` line 3309/3317 `fcn.0801667b`.
pub fn gxtb_get_kfock_post_cluster3_worker_call_contract(
) -> &'static GxtbKfockPostCluster3WorkerCallContract {
    &GXTB_KFOCK_POST_CLUSTER3_WORKER_CALL
}

/// Recover x64 `fcn.0801667b` scale setup from `0x1bc4632..0x1bc4646`.
pub fn gxtb_get_kfock_post_cluster3_worker_scales(
    worker_scale: Real,
) -> Result<GxtbKfockPostCluster3WorkerScales> {
    validate_kfock_post_cluster3_worker_scalar("worker_scale", worker_scale)?;
    Ok(GxtbKfockPostCluster3WorkerScales {
        diagonal: -0.5 * worker_scale,
        symmetric_pair: -0.25 * worker_scale,
        vector_pair_pre_sign: 0.25 * worker_scale,
    })
}

/// Apply the recovered scalar diagonal update at x64 `0x1bc4860..0x1bc4866`.
pub fn gxtb_get_kfock_post_cluster3_worker_apply_diagonal_scale(
    diagonal: Real,
    scales: GxtbKfockPostCluster3WorkerScales,
) -> Result<Real> {
    validate_kfock_post_cluster3_worker_scalar("diagonal", diagonal)?;
    validate_kfock_post_cluster3_worker_scalar("diagonal_scale", scales.diagonal)?;
    let updated = diagonal * scales.diagonal;
    validate_kfock_post_cluster3_worker_scalar("diagonal_update", updated)?;
    Ok(updated)
}

/// Apply the recovered symmetric pair update used by scalar and vector paths.
///
/// The scalar path at `0x1bc4910..0x1bc492a` multiplies `(left + right)` by
/// `-0.25 * worker_scale`; the vector path at `0x1bc49ba..0x1bc49da`
/// multiplies by `+0.25 * worker_scale` and flips the sign with `vxorpd`.
pub fn gxtb_get_kfock_post_cluster3_worker_symmetric_pair_value(
    left: Real,
    right: Real,
    scales: GxtbKfockPostCluster3WorkerScales,
) -> Result<Real> {
    validate_kfock_post_cluster3_worker_scalar("left", left)?;
    validate_kfock_post_cluster3_worker_scalar("right", right)?;
    validate_kfock_post_cluster3_worker_scalar("symmetric_pair_scale", scales.symmetric_pair)?;
    validate_kfock_post_cluster3_worker_scalar(
        "vector_pair_pre_sign_scale",
        scales.vector_pair_pre_sign,
    )?;
    let sum = left + right;
    validate_kfock_post_cluster3_worker_scalar("symmetric_pair_sum", sum)?;
    let updated = scales.symmetric_pair * sum;
    validate_kfock_post_cluster3_worker_scalar("symmetric_pair_update", updated)?;
    Ok(updated)
}

/// Apply the recovered `fcn.0801667b` in-place symmetric update to one selected slice.
///
/// The caller is responsible for selecting the descriptor-owned slice addressed
/// by `arg4` and the fixed loop-index slot `arg6`. This helper ports the local
/// update semantics recovered from the body:
/// diagonal slots use `-0.5 * worker_scale`, and every off-diagonal pair is
/// replaced on both sides by `-0.25 * worker_scale * (left + right)`.
pub fn gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
    mut current_slice: ArrayViewMut2<'_, Real>,
    worker_scale: Real,
) -> Result<()> {
    if current_slice.nrows() != current_slice.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.0801667b current slice must be square, got {:?}",
            current_slice.raw_dim()
        )));
    }
    let scales = gxtb_get_kfock_post_cluster3_worker_scales(worker_scale)?;
    for row in 0..current_slice.nrows() {
        for col in 0..current_slice.ncols() {
            validate_kfock_post_cluster3_worker_scalar(
                &format!("current_slice({row},{col})"),
                current_slice[[row, col]],
            )?;
        }
    }

    for row in 0..current_slice.nrows() {
        current_slice[[row, row]] = gxtb_get_kfock_post_cluster3_worker_apply_diagonal_scale(
            current_slice[[row, row]],
            scales,
        )?;
        for col in 0..row {
            let pair_value = gxtb_get_kfock_post_cluster3_worker_symmetric_pair_value(
                current_slice[[row, col]],
                current_slice[[col, row]],
                scales,
            )?;
            current_slice[[row, col]] = pair_value;
            current_slice[[col, row]] = pair_value;
        }
    }
    Ok(())
}

/// Reviewed x64 `fcn.08016cf2` semantic operations.
///
/// These operations come from the bounded worker body inside
/// `tblite_exchange_fock_mp_get_kfock_.a` at actual x64 addresses
/// `0x1bc4bf2..0x1bc65c3`. They are source-accumulator and output-store
/// assembly for the dense MFX/OFX boundary in SI Eqs. 150-156, not standalone
/// paper terms. If a paper-only exchange equation is added before the released
/// binary proves it is wired, the runtime contribution must be multiplied by a
/// named `0.0` prefactor at that equation boundary.
pub fn gxtb_get_kfock_outlined_worker_semantic_operations(
) -> &'static [GxtbKfockOutlinedWorkerSemanticOperation] {
    &GXTB_KFOCK_OUTLINED_WORKER_SEMANTIC_OPERATIONS
}

/// Reviewed scalar source operands consumed by `fcn.08016cf2`.
///
/// These records pin the assembly-level operands behind the same-index and
/// off-diagonal source-input structs. They deliberately stop before top-level
/// descriptor aliases or BO/onsite-RI/onsite-FX chemistry labels are assigned.
pub fn gxtb_get_kfock_outlined_worker_source_operand_roles(
) -> &'static [GxtbKfockOutlinedWorkerSourceOperandRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_SOURCE_OPERAND_ROLES
}

/// Reviewed source-base setup for `fcn.08016cf2` scalar source operands.
///
/// The source operand roles say what each inner-loop load reads; these records
/// add where the corresponding register base was prepared just before the
/// scalar loops. This is still a pre-descriptor bridge for the dense MFX/OFX
/// full-Fock worker under SI Eqs. 150-156, so no BO/onsite-RI/onsite-FX label
/// may be inferred from this table alone.
pub fn gxtb_get_kfock_outlined_worker_source_base_roles(
) -> &'static [GxtbKfockOutlinedWorkerSourceBaseRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_SOURCE_BASE_ROLES
}

/// Reviewed source-base seed ancestry for `fcn.08016cf2`.
///
/// These records chase the six fan-in-derived source bases back to
/// `iStack_800`, `iStack_860`, and `iStack_8c0`. They intentionally exclude
/// the mixed cursor bases so the fan-in ancestry cannot be confused with the
/// descriptor arithmetic recovered for the SI Eqs. 150-156 dense MFX/OFX
/// source-vector plumbing.
pub fn gxtb_get_kfock_outlined_worker_source_base_seed_roles(
) -> &'static [GxtbKfockOutlinedWorkerSourceBaseSeedRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_SOURCE_BASE_SEED_ROLES
}

/// Reviewed mixed source-base seed ancestry for `fcn.08016cf2`.
///
/// These records recover only the four non-fan-in cursor bases used by the
/// outlined dense MFX/OFX worker under SI Eqs. 150-156: `-0x930`, `-0x920`,
/// `-0x928`, and `-0x900`. The decompile proves descriptor ancestry
/// (`Var4A8`, `IStackD0`, and the hidden `Var760`/`Var720` pair), but it still
/// does not assign BO, onsite-RI, onsite-FX, or final MFX chemistry labels.
pub fn gxtb_get_kfock_outlined_worker_mixed_source_base_seed_roles(
) -> &'static [GxtbKfockOutlinedWorkerSourceBaseSeedRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_MIXED_SOURCE_BASE_SEED_ROLES
}

/// Reviewed source-view descriptor plan for `fcn.08016cf2`.
///
/// This merges operand offsets, source-base slots, and seed ancestry for the
/// SI Eqs. 150-156 dense MFX/OFX worker. It is the handoff point for future
/// safe value producers, not a claim that BO, onsite-RI, onsite-FX, or final
/// MFX chemistry ownership has been recovered.
pub fn gxtb_get_kfock_outlined_worker_source_view_descriptor_roles(
) -> &'static [GxtbKfockOutlinedWorkerSourceViewDescriptorRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_SOURCE_VIEW_DESCRIPTOR_ROLES
}

/// Expand same-index `fcn.08016cf2` source views into scalar loop inputs.
///
/// This is the checked Rust boundary for the decompiled operand roles:
/// `primary_weight`, `diagonal_source`, and `secondary_source` are read from
/// element `source_index + 1` because the x64 body uses `0x8(...)` loads for
/// those operands. All other source arrays are read at `source_index`.
pub fn gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views(
    views: GxtbKfockOutlinedWorkerSameIndexSourceViews<'_>,
) -> Result<Vec<GxtbKfockOutlinedWorkerSameIndexSourceInput>> {
    for (label, value) in [
        ("left_column_scale", views.left_column_scale),
        ("right_column_scale", views.right_column_scale),
        ("quadratic_column_scale", views.quadratic_column_scale),
        ("curvature_scale", views.curvature_scale),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    let direct_len = views.source_count;
    let offset_len =
        gxtb_get_kfock_outlined_worker_offset_source_len(views.source_count, "same-index")?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "primary_source",
        views.primary_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "primary_weight",
        views.primary_weight.len(),
        offset_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "left_source",
        views.left_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "right_source",
        views.right_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "quadratic_source",
        views.quadratic_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "diagonal_source",
        views.diagonal_source.len(),
        offset_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "secondary_source",
        views.secondary_source.len(),
        offset_len,
    )?;

    let mut inputs = Vec::with_capacity(views.source_count);
    for source_index in 0..views.source_count {
        let offset_index = source_index + 1;
        inputs.push(GxtbKfockOutlinedWorkerSameIndexSourceInput {
            primary_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "primary_source",
                views.primary_source,
                source_index,
            )?,
            primary_weight: gxtb_get_kfock_outlined_worker_source_view_value(
                "primary_weight",
                views.primary_weight,
                offset_index,
            )?,
            left_column_scale: views.left_column_scale,
            left_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "left_source",
                views.left_source,
                source_index,
            )?,
            right_column_scale: views.right_column_scale,
            right_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "right_source",
                views.right_source,
                source_index,
            )?,
            quadratic_column_scale: views.quadratic_column_scale,
            quadratic_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "quadratic_source",
                views.quadratic_source,
                source_index,
            )?,
            diagonal_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "diagonal_source",
                views.diagonal_source,
                offset_index,
            )?,
            secondary_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "secondary_source",
                views.secondary_source,
                offset_index,
            )?,
            curvature_scale: views.curvature_scale,
        });
    }

    Ok(inputs)
}

/// Expand off-diagonal `fcn.08016cf2` source views into scalar loop inputs.
///
/// The recovered off-diagonal operands use element `source_index + 1` for
/// `mixed_source` and `diagonal_source` and element `source_index` for the
/// remaining source arrays.
pub fn gxtb_get_kfock_outlined_worker_offdiagonal_source_inputs_from_views(
    views: GxtbKfockOutlinedWorkerOffdiagonalSourceViews<'_>,
) -> Result<Vec<GxtbKfockOutlinedWorkerOffdiagonalSourceInput>> {
    for (label, value) in [
        ("left_column_scale", views.left_column_scale),
        ("right_column_scale", views.right_column_scale),
        ("quadratic_column_scale", views.quadratic_column_scale),
        ("curvature_scale", views.curvature_scale),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    let direct_len = views.source_count;
    let offset_len =
        gxtb_get_kfock_outlined_worker_offset_source_len(views.source_count, "off-diagonal")?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "left_source",
        views.left_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "right_source",
        views.right_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "mixed_source",
        views.mixed_source.len(),
        offset_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "mixed_weight",
        views.mixed_weight.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "quadratic_source",
        views.quadratic_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "diagonal_source",
        views.diagonal_source.len(),
        offset_len,
    )?;

    let mut inputs = Vec::with_capacity(views.source_count);
    for source_index in 0..views.source_count {
        let offset_index = source_index + 1;
        inputs.push(GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
            left_column_scale: views.left_column_scale,
            left_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "left_source",
                views.left_source,
                source_index,
            )?,
            right_column_scale: views.right_column_scale,
            right_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "right_source",
                views.right_source,
                source_index,
            )?,
            mixed_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "mixed_source",
                views.mixed_source,
                offset_index,
            )?,
            mixed_weight: gxtb_get_kfock_outlined_worker_source_view_value(
                "mixed_weight",
                views.mixed_weight,
                source_index,
            )?,
            quadratic_column_scale: views.quadratic_column_scale,
            quadratic_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "quadratic_source",
                views.quadratic_source,
                source_index,
            )?,
            diagonal_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "diagonal_source",
                views.diagonal_source,
                offset_index,
            )?,
            curvature_scale: views.curvature_scale,
        });
    }

    Ok(inputs)
}

/// Reviewed x64 local-stack slots consumed by the `fcn.08016cf2` tail store.
///
/// This is the mechanical bridge between the hidden descriptor flow and
/// `gxtb_get_kfock_outlined_worker_store_pair`. The slots identify where the
/// primary output, primary weight, diagonal secondary weight, mirror weight,
/// and mirror output enter the recovered tail. They deliberately do not assign
/// final paper-level chemistry labels to `var_720`/`var_728`/`var_760`.
pub fn gxtb_get_kfock_outlined_worker_tail_slot_roles(
) -> &'static [GxtbKfockOutlinedWorkerTailSlotRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_TAIL_SLOT_ROLES
}

/// Reviewed seed expressions for the `fcn.08016cf2` tail slots.
pub fn gxtb_get_kfock_outlined_worker_tail_slot_seed_roles(
) -> &'static [GxtbKfockOutlinedWorkerTailSlotSeedRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_TAIL_SLOT_SEED_ROLES
}

/// Select scalar tail weights from explicit views using recovered store offsets.
///
/// The tail store at `0x1bc64f3..0x1bc6540` reads primary weight from the
/// `%r9` cursor without an extra offset, reads diagonal secondary weight as
/// `0x8(%rsi,%rcx,8)`, and reads mirror weight as `0x8(%rsi,%r10)`.
/// This helper keeps `%r10` provenance caller-owned while making the two
/// recovered element `+1` offsets explicit and bounds-checked.
pub fn gxtb_get_kfock_outlined_worker_tail_weights_from_views(
    views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    input: GxtbKfockOutlinedWorkerTailWeightIndexInput,
) -> Result<GxtbKfockOutlinedWorkerTailWeights> {
    Ok(GxtbKfockOutlinedWorkerTailWeights {
        primary_weight: gxtb_get_kfock_outlined_worker_tail_primary_weight_from_views(
            &views, input,
        )?,
        diagonal_secondary_weight:
            gxtb_get_kfock_outlined_worker_tail_diagonal_secondary_weight_from_views(&views, input)?,
        mirror_weight: gxtb_get_kfock_outlined_worker_tail_mirror_weight_from_views(&views, input)?,
    })
}

fn gxtb_get_kfock_outlined_worker_tail_primary_weight_from_views(
    views: &GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    input: GxtbKfockOutlinedWorkerTailWeightIndexInput,
) -> Result<Real> {
    gxtb_get_kfock_outlined_worker_source_view_value(
        "tail primary_weight",
        views.primary_weight.view(),
        input.primary_weight_cursor_index,
    )
}

fn gxtb_get_kfock_outlined_worker_tail_diagonal_secondary_weight_from_views(
    views: &GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    input: GxtbKfockOutlinedWorkerTailWeightIndexInput,
) -> Result<Real> {
    let diagonal_secondary_index =
        input.primary_register_index
            .checked_add(1)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB fcn.08016cf2 tail primary_register_index {} cannot apply recovered +1 diagonal-secondary offset",
                    input.primary_register_index
                ))
            })?;
    gxtb_get_kfock_outlined_worker_source_view_value(
        "tail diagonal_secondary_weight",
        views.diagonal_secondary_weight.view(),
        diagonal_secondary_index,
    )
}

fn gxtb_get_kfock_outlined_worker_tail_mirror_weight_from_views(
    views: &GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    input: GxtbKfockOutlinedWorkerTailWeightIndexInput,
) -> Result<Real> {
    let mirror_weight_index = input.mirror_weight_index.checked_add(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 tail mirror_weight_index {} cannot apply recovered +1 mirror-weight offset",
            input.mirror_weight_index
        ))
    })?;
    gxtb_get_kfock_outlined_worker_source_view_value(
        "tail mirror_weight",
        views.mirror_weight.view(),
        mirror_weight_index,
    )
}

/// Form the recovered same-index source terms before accumulator weighting.
///
/// This is the scalar reduction from the non-vectorized x64 same-index loop:
/// `0x1bc55f0..0x1bc563e`. In compact Rust form:
/// `primary_product = primary_source * primary_weight`,
/// `linear = primary_product + left_column_scale * left_source
///          + right_column_scale * right_source`,
/// `quadratic = quadratic_column_scale * quadratic_source
///             + diagonal_source^2`,
/// `main = curvature_scale * quadratic + linear`, and
/// `secondary = curvature_scale * diagonal_source * secondary_source
///              + primary_product`.
pub fn gxtb_get_kfock_outlined_worker_same_index_source_terms(
    input: GxtbKfockOutlinedWorkerSameIndexSourceInput,
) -> Result<GxtbKfockOutlinedWorkerSourceTerms> {
    for (label, value) in [
        ("primary_source", input.primary_source),
        ("primary_weight", input.primary_weight),
        ("left_column_scale", input.left_column_scale),
        ("left_source", input.left_source),
        ("right_column_scale", input.right_column_scale),
        ("right_source", input.right_source),
        ("quadratic_column_scale", input.quadratic_column_scale),
        ("quadratic_source", input.quadratic_source),
        ("diagonal_source", input.diagonal_source),
        ("secondary_source", input.secondary_source),
        ("curvature_scale", input.curvature_scale),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    let primary_product = input.primary_source * input.primary_weight;
    let linear = input
        .left_column_scale
        .mul_add(input.left_source, primary_product)
        + input.right_column_scale * input.right_source;
    let quadratic = input.diagonal_source.mul_add(
        input.diagonal_source,
        input.quadratic_column_scale * input.quadratic_source,
    );
    let main = input.curvature_scale.mul_add(quadratic, linear);
    let secondary = (input.diagonal_source * input.curvature_scale)
        .mul_add(input.secondary_source, primary_product);
    for (label, value) in [
        ("same_index_primary_product", primary_product),
        ("same_index_linear_source", linear),
        ("same_index_quadratic_source", quadratic),
        ("same_index_main_source_term", main),
        ("same_index_secondary_source_term", secondary),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    Ok(GxtbKfockOutlinedWorkerSourceTerms { main, secondary })
}

/// Form the recovered off-diagonal main source term before accumulator weighting.
///
/// This ports the scalar arithmetic at x64 `0x1bc5a10..0x1bc5a4b` up to the
/// value later consumed by `gxtb_get_kfock_outlined_worker_accumulate_main`.
/// The output is still a decompiled source term; final paper-level labels stay
/// outside this primitive until the descriptor index mapping is complete.
pub fn gxtb_get_kfock_outlined_worker_offdiagonal_source_term(
    input: GxtbKfockOutlinedWorkerOffdiagonalSourceInput,
) -> Result<Real> {
    for (label, value) in [
        ("left_column_scale", input.left_column_scale),
        ("left_source", input.left_source),
        ("right_column_scale", input.right_column_scale),
        ("right_source", input.right_source),
        ("mixed_source", input.mixed_source),
        ("mixed_weight", input.mixed_weight),
        ("quadratic_column_scale", input.quadratic_column_scale),
        ("quadratic_source", input.quadratic_source),
        ("diagonal_source", input.diagonal_source),
        ("curvature_scale", input.curvature_scale),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    let linear = input.left_column_scale * input.left_source
        + input.mixed_source * input.mixed_weight
        + input.right_column_scale * input.right_source;
    let quadratic = input.diagonal_source.mul_add(
        input.diagonal_source,
        input.quadratic_column_scale * input.quadratic_source,
    );
    let main = input.curvature_scale.mul_add(quadratic, linear);
    for (label, value) in [
        ("offdiagonal_linear_source", linear),
        ("offdiagonal_quadratic_source", quadratic),
        ("offdiagonal_main_source_term", main),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    Ok(main)
}

/// Apply the recovered negative fused main-accumulator update.
///
/// The off-diagonal scalar branch at `0x1bc5a4b` uses
/// `vfnmadd231sd %xmm12, %xmm17, %xmm5`, i.e.
/// `main_accumulator = -(main_term * main_weight) + main_accumulator`.
pub fn gxtb_get_kfock_outlined_worker_accumulate_main(
    main_accumulator: Real,
    main_term: Real,
    main_weight: Real,
) -> Result<Real> {
    validate_kfock_outlined_worker_scalar("main_accumulator", main_accumulator)?;
    validate_kfock_outlined_worker_scalar("main_term", main_term)?;
    validate_kfock_outlined_worker_scalar("main_weight", main_weight)?;

    let main_out = (-main_term).mul_add(main_weight, main_accumulator);
    if !main_out.is_finite() {
        return Err(Error::Numerical(format!(
            "g-xTB fcn.08016cf2 main accumulator is invalid: {main_out}"
        )));
    }
    Ok(main_out)
}

/// Apply the recovered same-index paired accumulator update.
///
/// The same-index scalar branch at `0x1bc5638..0x1bc563e` updates the secondary
/// accumulator with a positive fused multiply-add, then updates the main
/// accumulator with the same negative fused order used by the off-diagonal
/// branch. This is still a decompile-level source primitive for SI
/// Eqs. 150-156; final chemistry labels are assigned only after the surrounding
/// `get_kfock` descriptor indices are fully mapped.
pub fn gxtb_get_kfock_outlined_worker_accumulate_pair(
    main_accumulator: Real,
    secondary_accumulator: Real,
    main_term: Real,
    main_weight: Real,
    secondary_term: Real,
    secondary_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerAccumulatorResult> {
    validate_kfock_outlined_worker_scalar("main_accumulator", main_accumulator)?;
    validate_kfock_outlined_worker_scalar("secondary_accumulator", secondary_accumulator)?;
    validate_kfock_outlined_worker_scalar("main_term", main_term)?;
    validate_kfock_outlined_worker_scalar("main_weight", main_weight)?;
    validate_kfock_outlined_worker_scalar("secondary_term", secondary_term)?;
    validate_kfock_outlined_worker_scalar("secondary_weight", secondary_weight)?;

    let secondary_out = secondary_term.mul_add(secondary_weight, secondary_accumulator);
    let main_out =
        gxtb_get_kfock_outlined_worker_accumulate_main(main_accumulator, main_term, main_weight)?;
    if !secondary_out.is_finite() {
        return Err(Error::Numerical(format!(
            "g-xTB fcn.08016cf2 secondary accumulator is invalid: {secondary_out}"
        )));
    }

    Ok(GxtbKfockOutlinedWorkerAccumulatorResult {
        main: main_out,
        secondary: secondary_out,
    })
}

/// Apply the recovered scalar store at the tail of `fcn.08016cf2`.
///
/// The x64 worker first forms `primary_weight * main_accumulator`
/// (`0x1bc64f3`). For diagonal slots it writes the single primary output as
/// `primary + primary_weight * main_accumulator
///  + diagonal_secondary_weight * secondary_accumulator`
/// with the secondary term fused by `vfmadd231sd` at `0x1bc650b`.
/// For off-diagonal slots it writes the primary slot and a paired mirror slot,
/// with the mirror update fused by `vfmadd213sd` at `0x1bc653b`.
pub fn gxtb_get_kfock_outlined_worker_store_pair(
    primary: Real,
    mirror: Option<Real>,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
) -> Result<GxtbKfockOutlinedWorkerStoreResult> {
    for (label, value) in [
        ("primary", primary),
        ("primary_weight", primary_weight),
        ("diagonal_secondary_weight", diagonal_secondary_weight),
        ("mirror_weight", mirror_weight),
        ("main_accumulator", main_accumulator),
        ("secondary_accumulator", secondary_accumulator),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }
    if let Some(mirror_value) = mirror {
        validate_kfock_outlined_worker_scalar("mirror", mirror_value)?;
    }

    let primary_update = primary_weight * main_accumulator;
    if !primary_update.is_finite() {
        return Err(Error::Numerical(format!(
            "g-xTB fcn.08016cf2 primary store update is invalid: {primary_update}"
        )));
    }

    match mirror {
        Some(mirror_value) => {
            let primary_out = primary + primary_update;
            let mirror_out = main_accumulator.mul_add(mirror_weight, mirror_value);
            if !primary_out.is_finite() || !mirror_out.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB fcn.08016cf2 off-diagonal store is invalid: primary={primary_out}, mirror={mirror_out}"
                )));
            }
            Ok(GxtbKfockOutlinedWorkerStoreResult {
                primary: primary_out,
                mirror: Some(mirror_out),
            })
        }
        None => {
            let primary_out =
                secondary_accumulator.mul_add(diagonal_secondary_weight, primary + primary_update);
            if !primary_out.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB fcn.08016cf2 diagonal store is invalid: {primary_out}"
                )));
            }
            Ok(GxtbKfockOutlinedWorkerStoreResult {
                primary: primary_out,
                mirror: None,
            })
        }
    }
}

/// Apply the recovered `fcn.08016cf2` tail store to explicit output slices.
///
/// The x64 tail writes one primary output slot in both branches and, for
/// off-diagonal slots, one paired mirror output slot. The surrounding descriptor
/// and index mapping is still decompile-gated, so callers must pass explicit
/// output slices and indices. This function only ports the reviewed writeback
/// mechanics from `0x1bc64f3..0x1bc6540`.
pub fn gxtb_get_kfock_outlined_worker_store_tail(
    mut primary_output: ArrayViewMut1<'_, Real>,
    mirror_output: Option<ArrayViewMut1<'_, Real>>,
    primary_index: usize,
    mirror_index: usize,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
) -> Result<()> {
    if primary_index >= primary_output.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 primary output index {primary_index} is out of bounds for length {}",
            primary_output.len()
        )));
    }

    let primary_value = primary_output[primary_index];
    match mirror_output {
        Some(mut mirror_output) => {
            if mirror_index >= mirror_output.len() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB fcn.08016cf2 mirror output index {mirror_index} is out of bounds for length {}",
                    mirror_output.len()
                )));
            }
            let result = gxtb_get_kfock_outlined_worker_store_pair(
                primary_value,
                Some(mirror_output[mirror_index]),
                primary_weight,
                diagonal_secondary_weight,
                mirror_weight,
                main_accumulator,
                secondary_accumulator,
            )?;
            primary_output[primary_index] = result.primary;
            if let Some(mirror_value) = result.mirror {
                mirror_output[mirror_index] = mirror_value;
            }
        }
        None => {
            let result = gxtb_get_kfock_outlined_worker_store_pair(
                primary_value,
                None,
                primary_weight,
                diagonal_secondary_weight,
                mirror_weight,
                main_accumulator,
                secondary_accumulator,
            )?;
            primary_output[primary_index] = result.primary;
        }
    }

    Ok(())
}

/// Translate recovered `fcn.08016cf2` tail registers to Rust slice indices.
///
/// The reviewed x64 tail compares raw `%rcx` with `%rdi` to choose the
/// same-index branch. Primary writes and diagonal secondary-weight loads use
/// `0x8(%r8,%rcx,8)` / `0x8(%rsi,%rcx,8)`, so the raw `%rcx` register value
/// maps to element index `rcx + 1` in the Rust primary-output view. The mirror
/// branch stores through `%r14` as `(%r14)` after the caller-owned cursor is
/// restored from `-0xa50`, so that cursor maps directly to the mirror view.
pub fn gxtb_get_kfock_outlined_worker_tail_indices(
    input: GxtbKfockOutlinedWorkerTailIndexInput,
) -> Result<GxtbKfockOutlinedWorkerTailIndices> {
    let primary_output_index = input.primary_register_index.checked_add(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 primary register index {} cannot apply recovered +1 output offset",
            input.primary_register_index
        ))
    })?;
    let branch = if input.primary_register_index == input.diagonal_compare_index {
        GxtbKfockOutlinedWorkerTailBranch::SameIndex
    } else {
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
    };
    let mirror_output_index = match branch {
        GxtbKfockOutlinedWorkerTailBranch::SameIndex => None,
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal => Some(input.mirror_cursor_index),
    };

    Ok(GxtbKfockOutlinedWorkerTailIndices {
        branch,
        primary_output_index,
        mirror_output_index,
    })
}

/// Replay the recovered nested `%rcx`/`%rdi` tail-index loop.
///
/// The bounded worker prologue zeroes `%rcx` for the outer primary loop at
/// `0x1bc50e7` and `%rdi` for the inner compare loop at `0x1bc51fe`.
/// The tail then increments `%rdi` and the mirror cursor after every store
/// (`0x1bc6545..0x1bc6553`) before advancing `%rcx` at `0x1bc656f`. This
/// helper exposes that order as checked Rust indices; it does not execute any
/// chemistry-labeled source arithmetic.
pub fn gxtb_get_kfock_outlined_worker_tail_index_sequence(
    input: GxtbKfockOutlinedWorkerTailLoopInput,
) -> Result<Vec<GxtbKfockOutlinedWorkerTailLoopSlot>> {
    let slot_total = input
        .slot_count
        .checked_mul(input.slot_count)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB fcn.08016cf2 tail loop slot count {} overflows usize when squared",
                input.slot_count
            ))
        })?;
    let mut slots = Vec::with_capacity(slot_total);
    let mut mirror_cursor = input.mirror_cursor_start;

    for primary_register_index in 0..input.slot_count {
        for diagonal_compare_index in 0..input.slot_count {
            let raw = GxtbKfockOutlinedWorkerTailIndexInput {
                primary_register_index,
                diagonal_compare_index,
                mirror_cursor_index: mirror_cursor,
            };
            let indices = gxtb_get_kfock_outlined_worker_tail_indices(raw)?;
            slots.push(GxtbKfockOutlinedWorkerTailLoopSlot { raw, indices });
            if slots.len() != slot_total {
                mirror_cursor = mirror_cursor.checked_add(1).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB fcn.08016cf2 mirror cursor overflows after slot {}",
                        slots.len() - 1
                    ))
                })?;
            }
        }
    }

    Ok(slots)
}

/// Apply the recovered tail writeback after translating raw x64 tail indices.
pub fn gxtb_get_kfock_outlined_worker_store_tail_from_recovered_indices(
    primary_output: ArrayViewMut1<'_, Real>,
    mirror_output: Option<ArrayViewMut1<'_, Real>>,
    indices: GxtbKfockOutlinedWorkerTailIndexInput,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
) -> Result<GxtbKfockOutlinedWorkerTailIndices> {
    let tail_indices = gxtb_get_kfock_outlined_worker_tail_indices(indices)?;

    match tail_indices.branch {
        GxtbKfockOutlinedWorkerTailBranch::SameIndex => {
            gxtb_get_kfock_outlined_worker_store_tail(
                primary_output,
                None,
                tail_indices.primary_output_index,
                0,
                primary_weight,
                diagonal_secondary_weight,
                mirror_weight,
                main_accumulator,
                secondary_accumulator,
            )?;
        }
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal => {
            let mirror_output = mirror_output.ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB fcn.08016cf2 off-diagonal recovered tail indices need a mirror output view"
                        .into(),
                )
            })?;
            let mirror_index = tail_indices.mirror_output_index.ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB fcn.08016cf2 off-diagonal recovered tail indices lost mirror cursor"
                        .into(),
                )
            })?;
            gxtb_get_kfock_outlined_worker_store_tail(
                primary_output,
                Some(mirror_output),
                tail_indices.primary_output_index,
                mirror_index,
                primary_weight,
                diagonal_secondary_weight,
                mirror_weight,
                main_accumulator,
                secondary_accumulator,
            )?;
        }
    }

    Ok(tail_indices)
}

/// Apply one recovered same-index `fcn.08016cf2` slot update.
///
/// This composes the same-index accumulator FMA sequence
/// (`0x1bc5638..0x1bc563e`) with the diagonal tail writeback
/// (`0x1bc64f3..0x1bc6512`). The caller still supplies explicit source terms,
/// weights, and output index because the descriptor-to-chemistry mapping is not
/// complete enough for a production `get_kfock` worker loop.
pub fn gxtb_get_kfock_outlined_worker_store_same_index_slot(
    primary_output: ArrayViewMut1<'_, Real>,
    primary_index: usize,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
    main_term: Real,
    main_weight: Real,
    secondary_term: Real,
    secondary_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerAccumulatorResult> {
    let accumulators = gxtb_get_kfock_outlined_worker_accumulate_pair(
        main_accumulator,
        secondary_accumulator,
        main_term,
        main_weight,
        secondary_term,
        secondary_weight,
    )?;
    gxtb_get_kfock_outlined_worker_store_tail(
        primary_output,
        None,
        primary_index,
        0,
        primary_weight,
        diagonal_secondary_weight,
        0.0,
        accumulators.main,
        accumulators.secondary,
    )?;
    Ok(accumulators)
}

/// Apply one recovered off-diagonal `fcn.08016cf2` slot update.
///
/// This composes the off-diagonal main-accumulator FMA at `0x1bc5a4b` with the
/// primary+mirror tail writeback at `0x1bc6526..0x1bc6540`. Source terms and
/// indices remain explicit until the surrounding descriptor flow is fully
/// assigned to BO/MFX chemistry labels.
pub fn gxtb_get_kfock_outlined_worker_store_offdiagonal_slot(
    primary_output: ArrayViewMut1<'_, Real>,
    mirror_output: ArrayViewMut1<'_, Real>,
    primary_index: usize,
    mirror_index: usize,
    primary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    main_term: Real,
    main_weight: Real,
) -> Result<Real> {
    let main =
        gxtb_get_kfock_outlined_worker_accumulate_main(main_accumulator, main_term, main_weight)?;
    gxtb_get_kfock_outlined_worker_store_tail(
        primary_output,
        Some(mirror_output),
        primary_index,
        mirror_index,
        primary_weight,
        0.0,
        mirror_weight,
        main,
        0.0,
    )?;
    Ok(main)
}

/// Apply one same-index slot update from recovered scalar source inputs.
///
/// This is the next composition boundary for `fcn.08016cf2`: source-term
/// reduction (`0x1bc55f0..0x1bc563e`), accumulator update, and diagonal tail
/// writeback are all ported, while descriptor iteration and chemistry labels
/// remain outside the helper.
pub fn gxtb_get_kfock_outlined_worker_store_same_index_source_slot(
    primary_output: ArrayViewMut1<'_, Real>,
    primary_index: usize,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
    source_input: GxtbKfockOutlinedWorkerSameIndexSourceInput,
    main_weight: Real,
    secondary_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerAccumulatorResult> {
    let source_terms = gxtb_get_kfock_outlined_worker_same_index_source_terms(source_input)?;
    gxtb_get_kfock_outlined_worker_store_same_index_slot(
        primary_output,
        primary_index,
        primary_weight,
        diagonal_secondary_weight,
        main_accumulator,
        secondary_accumulator,
        source_terms.main,
        main_weight,
        source_terms.secondary,
        secondary_weight,
    )
}

/// Apply one off-diagonal slot update from recovered scalar source inputs.
///
/// This composes the off-diagonal source reduction at `0x1bc5a10..0x1bc5a4b`
/// with the already recovered negative accumulator and paired tail writeback.
pub fn gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slot(
    primary_output: ArrayViewMut1<'_, Real>,
    mirror_output: ArrayViewMut1<'_, Real>,
    primary_index: usize,
    mirror_index: usize,
    primary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    source_input: GxtbKfockOutlinedWorkerOffdiagonalSourceInput,
    main_weight: Real,
) -> Result<Real> {
    let main_term = gxtb_get_kfock_outlined_worker_offdiagonal_source_term(source_input)?;
    gxtb_get_kfock_outlined_worker_store_offdiagonal_slot(
        primary_output,
        mirror_output,
        primary_index,
        mirror_index,
        primary_weight,
        mirror_weight,
        main_accumulator,
        main_term,
        main_weight,
    )
}

/// Accumulate the recovered same-index inner source loop for one tail slot.
///
/// The x64 `fcn.08016cf2` same-index path loops over source columns at
/// `0x1bc55f0..0x1bc564d`, updating the secondary accumulator first and the
/// negative main accumulator second, then performs a single diagonal tail
/// writeback. The caller supplies already-expanded scalar source inputs so this
/// helper stays below the unresolved descriptor-to-chemistry labeling layer.
pub fn gxtb_get_kfock_outlined_worker_accumulate_same_index_source_slice(
    source_inputs: &[GxtbKfockOutlinedWorkerSameIndexSourceInput],
    main_accumulator: Real,
    secondary_accumulator: Real,
    main_weight: Real,
    secondary_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerAccumulatorResult> {
    validate_kfock_outlined_worker_scalar("main_accumulator", main_accumulator)?;
    validate_kfock_outlined_worker_scalar("secondary_accumulator", secondary_accumulator)?;
    validate_kfock_outlined_worker_scalar("main_weight", main_weight)?;
    validate_kfock_outlined_worker_scalar("secondary_weight", secondary_weight)?;

    let mut accumulators = GxtbKfockOutlinedWorkerAccumulatorResult {
        main: main_accumulator,
        secondary: secondary_accumulator,
    };
    for &source_input in source_inputs {
        let source_terms = gxtb_get_kfock_outlined_worker_same_index_source_terms(source_input)?;
        accumulators = gxtb_get_kfock_outlined_worker_accumulate_pair(
            accumulators.main,
            accumulators.secondary,
            source_terms.main,
            main_weight,
            source_terms.secondary,
            secondary_weight,
        )?;
    }

    Ok(accumulators)
}

/// Accumulate the recovered off-diagonal inner source loop for one tail slot.
///
/// This ports the scalar loop at `0x1bc5a10..0x1bc5a54`: every source column
/// contributes one off-diagonal main term, and the tail later writes both the
/// primary and mirror outputs from the final main accumulator.
pub fn gxtb_get_kfock_outlined_worker_accumulate_offdiagonal_source_slice(
    source_inputs: &[GxtbKfockOutlinedWorkerOffdiagonalSourceInput],
    main_accumulator: Real,
    main_weight: Real,
) -> Result<Real> {
    validate_kfock_outlined_worker_scalar("main_accumulator", main_accumulator)?;
    validate_kfock_outlined_worker_scalar("main_weight", main_weight)?;

    let mut main = main_accumulator;
    for &source_input in source_inputs {
        let source_term = gxtb_get_kfock_outlined_worker_offdiagonal_source_term(source_input)?;
        main = gxtb_get_kfock_outlined_worker_accumulate_main(main, source_term, main_weight)?;
    }

    Ok(main)
}

/// Apply one recovered same-index source slice and its translated tail store.
pub fn gxtb_get_kfock_outlined_worker_store_same_index_source_slice_from_recovered_indices(
    primary_output: ArrayViewMut1<'_, Real>,
    indices: GxtbKfockOutlinedWorkerTailIndexInput,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
    source_inputs: &[GxtbKfockOutlinedWorkerSameIndexSourceInput],
    main_weight: Real,
    secondary_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerSameIndexSourceSliceResult> {
    let tail_indices = gxtb_get_kfock_outlined_worker_tail_indices(indices)?;
    if tail_indices.branch != GxtbKfockOutlinedWorkerTailBranch::SameIndex {
        return Err(Error::InvalidInput(
            "g-xTB fcn.08016cf2 same-index source slice requires a recovered same-index tail branch"
                .into(),
        ));
    }

    let accumulators = gxtb_get_kfock_outlined_worker_accumulate_same_index_source_slice(
        source_inputs,
        main_accumulator,
        secondary_accumulator,
        main_weight,
        secondary_weight,
    )?;
    gxtb_get_kfock_outlined_worker_store_tail(
        primary_output,
        None,
        tail_indices.primary_output_index,
        0,
        primary_weight,
        diagonal_secondary_weight,
        0.0,
        accumulators.main,
        accumulators.secondary,
    )?;

    Ok(GxtbKfockOutlinedWorkerSameIndexSourceSliceResult {
        tail_indices,
        accumulators,
    })
}

/// Apply one recovered off-diagonal source slice and its translated tail store.
pub fn gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slice_from_recovered_indices(
    primary_output: ArrayViewMut1<'_, Real>,
    mirror_output: ArrayViewMut1<'_, Real>,
    indices: GxtbKfockOutlinedWorkerTailIndexInput,
    primary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    source_inputs: &[GxtbKfockOutlinedWorkerOffdiagonalSourceInput],
    main_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerOffdiagonalSourceSliceResult> {
    let tail_indices = gxtb_get_kfock_outlined_worker_tail_indices(indices)?;
    if tail_indices.branch != GxtbKfockOutlinedWorkerTailBranch::OffDiagonal {
        return Err(Error::InvalidInput(
            "g-xTB fcn.08016cf2 off-diagonal source slice requires a recovered off-diagonal tail branch"
                .into(),
        ));
    }
    let mirror_index = tail_indices.mirror_output_index.ok_or_else(|| {
        Error::InvalidInput(
            "g-xTB fcn.08016cf2 off-diagonal source slice lost mirror cursor".into(),
        )
    })?;

    let main_accumulator = gxtb_get_kfock_outlined_worker_accumulate_offdiagonal_source_slice(
        source_inputs,
        main_accumulator,
        main_weight,
    )?;
    gxtb_get_kfock_outlined_worker_store_tail(
        primary_output,
        Some(mirror_output),
        tail_indices.primary_output_index,
        mirror_index,
        primary_weight,
        0.0,
        mirror_weight,
        main_accumulator,
        0.0,
    )?;

    Ok(GxtbKfockOutlinedWorkerOffdiagonalSourceSliceResult {
        tail_indices,
        main_accumulator,
    })
}

/// Apply caller-expanded source slots in the recovered `fcn.08016cf2` loop order.
///
/// This is the first full control-flow composition for the outlined worker:
/// it replays the recovered nested `%rcx`/`%rdi` tail order, validates that
/// caller-expanded source slices match the expected same-index/off-diagonal
/// branch at every slot, then delegates each slot to the reviewed source-slice
/// reducers and tail writebacks. The source slices are still caller-expanded,
/// so this helper does not assign final BO/onsite-RI/onsite-FX labels.
pub fn gxtb_get_kfock_outlined_worker_apply_expanded_source_slots(
    mut primary_output: ArrayViewMut1<'_, Real>,
    mut mirror_output: ArrayViewMut1<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    expanded_slots: &[GxtbKfockOutlinedWorkerExpandedSlot<'_>],
) -> Result<Vec<GxtbKfockOutlinedWorkerExpandedSlotResult>> {
    let tail_sequence = gxtb_get_kfock_outlined_worker_tail_index_sequence(loop_input)?;
    if expanded_slots.len() != tail_sequence.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 expanded source slot count {} does not match recovered tail sequence length {}",
            expanded_slots.len(),
            tail_sequence.len()
        )));
    }

    for (slot_index, (expanded_slot, tail_slot)) in
        expanded_slots.iter().zip(tail_sequence.iter()).enumerate()
    {
        let expanded_branch = match expanded_slot {
            GxtbKfockOutlinedWorkerExpandedSlot::SameIndex(_) => {
                GxtbKfockOutlinedWorkerTailBranch::SameIndex
            }
            GxtbKfockOutlinedWorkerExpandedSlot::OffDiagonal(_) => {
                GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
            }
        };
        if expanded_branch != tail_slot.indices.branch {
            return Err(Error::InvalidInput(format!(
                "g-xTB fcn.08016cf2 expanded source slot {slot_index} has branch {:?}, expected {:?} from recovered tail sequence",
                expanded_branch,
                tail_slot.indices.branch
            )));
        }
    }

    let mut results = Vec::with_capacity(tail_sequence.len());
    for (expanded_slot, tail_slot) in expanded_slots.iter().zip(tail_sequence.iter()) {
        match *expanded_slot {
            GxtbKfockOutlinedWorkerExpandedSlot::SameIndex(slot) => {
                let result =
                    gxtb_get_kfock_outlined_worker_store_same_index_source_slice_from_recovered_indices(
                        primary_output.view_mut(),
                        tail_slot.raw,
                        slot.primary_weight,
                        slot.diagonal_secondary_weight,
                        slot.main_accumulator,
                        slot.secondary_accumulator,
                        slot.source_inputs,
                        slot.main_weight,
                        slot.secondary_weight,
                    )?;
                results.push(GxtbKfockOutlinedWorkerExpandedSlotResult {
                    tail_indices: result.tail_indices,
                    main_accumulator: result.accumulators.main,
                    secondary_accumulator: Some(result.accumulators.secondary),
                });
            }
            GxtbKfockOutlinedWorkerExpandedSlot::OffDiagonal(slot) => {
                let result =
                    gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slice_from_recovered_indices(
                        primary_output.view_mut(),
                        mirror_output.view_mut(),
                        tail_slot.raw,
                        slot.primary_weight,
                        slot.mirror_weight,
                        slot.main_accumulator,
                        slot.source_inputs,
                        slot.main_weight,
                    )?;
                results.push(GxtbKfockOutlinedWorkerExpandedSlotResult {
                    tail_indices: result.tail_indices,
                    main_accumulator: result.main_accumulator,
                    secondary_accumulator: None,
                });
            }
        }
    }

    Ok(results)
}

/// Apply view-backed source slots in the recovered `fcn.08016cf2` loop order.
///
/// g-xTB SI Eqs. 150-156 define dense, density-dependent MFX/OFX Fock
/// contributions. This helper recovers only the binary worker layer underneath
/// that equation boundary: source-vector offset selection, branch-specific
/// tail-weight selection, accumulator updates, and writeback order. It must
/// stay below paper-level chemistry labeling until the surrounding source
/// producers identify which descriptor backs each source vector.
pub fn gxtb_get_kfock_outlined_worker_apply_source_view_slots(
    mut primary_output: ArrayViewMut1<'_, Real>,
    mut mirror_output: ArrayViewMut1<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    source_view_slots: &[GxtbKfockOutlinedWorkerSourceViewSlot<'_>],
) -> Result<Vec<GxtbKfockOutlinedWorkerExpandedSlotResult>> {
    let tail_sequence = gxtb_get_kfock_outlined_worker_tail_index_sequence(loop_input)?;
    if source_view_slots.len() != tail_sequence.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 source-view slot count {} does not match recovered tail sequence length {}",
            source_view_slots.len(),
            tail_sequence.len()
        )));
    }

    for (slot_index, (source_view_slot, tail_slot)) in source_view_slots
        .iter()
        .zip(tail_sequence.iter())
        .enumerate()
    {
        let source_branch = match source_view_slot {
            GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(_) => {
                GxtbKfockOutlinedWorkerTailBranch::SameIndex
            }
            GxtbKfockOutlinedWorkerSourceViewSlot::OffDiagonal(_) => {
                GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
            }
        };
        if source_branch != tail_slot.indices.branch {
            return Err(Error::InvalidInput(format!(
                "g-xTB fcn.08016cf2 source-view slot {slot_index} has branch {:?}, expected {:?} from recovered tail sequence",
                source_branch,
                tail_slot.indices.branch
            )));
        }

        let tail_weight_indices = match source_view_slot {
            GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(slot) => slot.tail_weight_indices,
            GxtbKfockOutlinedWorkerSourceViewSlot::OffDiagonal(slot) => slot.tail_weight_indices,
        };
        if tail_weight_indices.primary_register_index != tail_slot.raw.primary_register_index {
            return Err(Error::InvalidInput(format!(
                "g-xTB fcn.08016cf2 source-view slot {slot_index} primary_register_index {} does not match recovered tail rcx {}",
                tail_weight_indices.primary_register_index,
                tail_slot.raw.primary_register_index
            )));
        }
    }

    let mut results = Vec::with_capacity(tail_sequence.len());
    for (source_view_slot, tail_slot) in source_view_slots.iter().zip(tail_sequence.iter()) {
        match source_view_slot {
            GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(slot) => {
                let primary_weight = gxtb_get_kfock_outlined_worker_tail_primary_weight_from_views(
                    &tail_weight_views,
                    slot.tail_weight_indices,
                )?;
                let diagonal_secondary_weight =
                    gxtb_get_kfock_outlined_worker_tail_diagonal_secondary_weight_from_views(
                        &tail_weight_views,
                        slot.tail_weight_indices,
                    )?;
                let source_inputs =
                    gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views(
                        slot.source_views.clone(),
                    )?;
                let result =
                    gxtb_get_kfock_outlined_worker_store_same_index_source_slice_from_recovered_indices(
                        primary_output.view_mut(),
                        tail_slot.raw,
                        primary_weight,
                        diagonal_secondary_weight,
                        slot.main_accumulator,
                        slot.secondary_accumulator,
                        &source_inputs,
                        slot.main_weight,
                        slot.secondary_weight,
                    )?;
                results.push(GxtbKfockOutlinedWorkerExpandedSlotResult {
                    tail_indices: result.tail_indices,
                    main_accumulator: result.accumulators.main,
                    secondary_accumulator: Some(result.accumulators.secondary),
                });
            }
            GxtbKfockOutlinedWorkerSourceViewSlot::OffDiagonal(slot) => {
                let primary_weight = gxtb_get_kfock_outlined_worker_tail_primary_weight_from_views(
                    &tail_weight_views,
                    slot.tail_weight_indices,
                )?;
                let mirror_weight = gxtb_get_kfock_outlined_worker_tail_mirror_weight_from_views(
                    &tail_weight_views,
                    slot.tail_weight_indices,
                )?;
                let source_inputs =
                    gxtb_get_kfock_outlined_worker_offdiagonal_source_inputs_from_views(
                        slot.source_views.clone(),
                    )?;
                let result =
                    gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slice_from_recovered_indices(
                        primary_output.view_mut(),
                        mirror_output.view_mut(),
                        tail_slot.raw,
                        primary_weight,
                        mirror_weight,
                        slot.main_accumulator,
                        &source_inputs,
                        slot.main_weight,
                    )?;
                results.push(GxtbKfockOutlinedWorkerExpandedSlotResult {
                    tail_indices: result.tail_indices,
                    main_accumulator: result.main_accumulator,
                    secondary_accumulator: None,
                });
            }
        }
    }

    Ok(results)
}

fn gxtb_get_kfock_outlined_worker_offset_source_len(
    source_count: usize,
    branch: &str,
) -> Result<usize> {
    if source_count == 0 {
        return Ok(0);
    }
    source_count.checked_add(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {branch} source_count {source_count} cannot apply recovered +1 operand offset"
        ))
    })
}

fn gxtb_validate_kfock_outlined_worker_source_view_len(
    label: &str,
    actual: usize,
    required: usize,
) -> Result<()> {
    if actual < required {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 source view {label} needs at least {required} elements, got {actual}"
        )));
    }
    Ok(())
}

fn gxtb_get_kfock_outlined_worker_source_view_value(
    label: &str,
    view: ArrayView1<'_, Real>,
    index: usize,
) -> Result<Real> {
    let value = view.get(index).copied().ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 source view {label} index {index} is out of bounds for length {}",
            view.len()
        ))
    })?;
    validate_kfock_outlined_worker_scalar(label, value)?;
    Ok(value)
}

fn validate_kfock_outlined_worker_scalar(label: &str, value: Real) -> Result<()> {
    if !value.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 scalar {label} must be finite, got {value}"
        )));
    }
    Ok(())
}

fn validate_kfock_post_cluster3_worker_scalar(label: &str, value: Real) -> Result<()> {
    if !value.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.0801667b scalar {label} must be finite, got {value}"
        )));
    }
    Ok(())
}

/// Reviewed decompiled call contract for one Hadamard helper invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockRecoveredCallContract {
    /// 1-based line in `get_kfock_call_slices.md` for this helper call.
    pub evidence_line: usize,
    pub op: GxtbKfockHadamardOp,
    pub source: Option<GxtbKfockRecoveredDescriptor>,
    pub target: Option<GxtbKfockRecoveredDescriptor>,
    pub object_slot: Option<GxtbKfockRecoveredObjectSlot>,
    /// Decompiled object/temporary expression feeding the helper scale slot.
    ///
    /// This preserves x64 source identity such as `iVar43 + 0x1a0` versus
    /// `iStack_3c0 + 0x1a0`; it is not a final chemistry label.
    pub object_expression: Option<&'static str>,
    pub literal_selectors: &'static [&'static str],
}

const GXTB_KFOCK_CLUSTER1_CONTRACT: [GxtbKfockRecoveredCallContract; 4] = [
    GxtbKfockRecoveredCallContract {
        evidence_line: 2648,
        op: GxtbKfockHadamardOp::Shell,
        source: Some(GxtbKfockRecoveredDescriptor::Var760),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::ShellExtent0x4c),
        object_expression: Some("iVar47 + 0x4c"),
        literal_selectors: &[],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 2662,
        op: GxtbKfockHadamardOp::Atom,
        source: Some(GxtbKfockRecoveredDescriptor::Var760),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::AtomBocorr0x350),
        object_expression: Some("iVar43 + 0x350"),
        literal_selectors: &["obj.__NLITPACK_2.0.3.a"],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 2672,
        op: GxtbKfockHadamardOp::OnsiteFx,
        source: Some(GxtbKfockRecoveredDescriptor::Var760),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteFx0x1a0),
        object_expression: Some("iVar43 + 0x1a0"),
        literal_selectors: &["obj.__NLITPACK_0.0.3.a", "obj.__NLITPACK_3.0.3.a"],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 2682,
        op: GxtbKfockHadamardOp::OnsiteRi,
        source: Some(GxtbKfockRecoveredDescriptor::Var760),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteRi0x290),
        object_expression: Some("iVar43 + 0x290"),
        literal_selectors: &["obj.__NLITPACK_4.0.3.a"],
    },
];

const GXTB_KFOCK_CLUSTER2_CONTRACT: [GxtbKfockRecoveredCallContract; 3] = [
    GxtbKfockRecoveredCallContract {
        evidence_line: 2882,
        op: GxtbKfockHadamardOp::OnsiteFx,
        source: Some(GxtbKfockRecoveredDescriptor::IStackBc0),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteFx0x1a0),
        object_expression: Some("iStack_d0 + 0x1a0"),
        literal_selectors: &["obj.__NLITPACK_0.0.3.a"],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 2911,
        op: GxtbKfockHadamardOp::OnsiteRi,
        source: Some(GxtbKfockRecoveredDescriptor::IStackB60),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteRi0x290),
        object_expression: Some("iVar55 + 0x290"),
        literal_selectors: &["obj.__NLITPACK_4.0.3.a"],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 2932,
        op: GxtbKfockHadamardOp::Shell,
        source: Some(GxtbKfockRecoveredDescriptor::IStackB00),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::ShellExtent0x4c),
        object_expression: Some("iVar23 + 0x4c"),
        literal_selectors: &[],
    },
];

const GXTB_KFOCK_CLUSTER3_CONTRACT: [GxtbKfockRecoveredCallContract; 3] = [
    GxtbKfockRecoveredCallContract {
        evidence_line: 3120,
        op: GxtbKfockHadamardOp::Shell,
        source: Some(GxtbKfockRecoveredDescriptor::IStackAa0),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::ShellExtent0x4c),
        object_expression: Some("iVar53 + 0x4c"),
        literal_selectors: &[],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 3148,
        op: GxtbKfockHadamardOp::OnsiteFx,
        source: Some(GxtbKfockRecoveredDescriptor::IStackA40),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteFx0x1a0),
        object_expression: Some("iStack_3c0 + 0x1a0"),
        literal_selectors: &["obj.__NLITPACK_0.0.3.a"],
    },
    GxtbKfockRecoveredCallContract {
        evidence_line: 3175,
        op: GxtbKfockHadamardOp::OnsiteRi,
        source: Some(GxtbKfockRecoveredDescriptor::IStack9e0),
        target: Some(GxtbKfockRecoveredDescriptor::IStack920),
        object_slot: Some(GxtbKfockRecoveredObjectSlot::OnsiteRi0x290),
        object_expression: Some("iVar28"),
        literal_selectors: &["obj.__NLITPACK_4.0.3.a"],
    },
];

/// Recovered argument roles for the x64 `shell_hadamard_add` worker body.
///
/// The outer helper passes visible arg1 as the shell extent descriptor
/// (`object + 0x4c`), but `fcn.08031839` loads the real shell-pair scale from
/// visible arg4. Keeping that distinction explicit prevents the scale-label
/// boundary from confusing the loop-extent descriptor with the numeric scale
/// matrix consumed by the FMA loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockShellHadamardWorkerArgumentContract {
    pub evidence_line: usize,
    pub worker_symbol: &'static str,
    pub shell_extent_arg1: &'static str,
    pub shell_metadata_arg2: &'static str,
    pub shell_metadata_arg3: &'static str,
    pub shell_scale_arg4: &'static str,
    pub source_arg5: GxtbKfockRecoveredDescriptor,
    pub target_hidden_arg: GxtbKfockRecoveredDescriptor,
    pub prefactor_arg6_literal: &'static str,
    pub mode_hidden_arg: Option<i32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockShellHadamardWorkerArgumentContractSet {
    pub cluster1: GxtbKfockShellHadamardWorkerArgumentContract,
    pub cluster2: GxtbKfockShellHadamardWorkerArgumentContract,
    pub cluster3: GxtbKfockShellHadamardWorkerArgumentContract,
}

/// Descriptor fields for the shell-helper visible arg4 real scale matrix.
///
/// `fcn.08031839` reads shell-scale values as
/// `data + outer_stride * (outer_shell - 1) + inner_stride * inner_shell`.
/// The base pointer is represented by the start of `data[base_offset..]`, and
/// strides are element-normalized rather than byte counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockShellScaleArg4DescriptorInput {
    pub base_offset: usize,
    pub shells: usize,
    pub outer_stride: isize,
    pub inner_stride: isize,
}

const GXTB_KFOCK_SHELL_WORKER_CLUSTER1: GxtbKfockShellHadamardWorkerArgumentContract =
    GxtbKfockShellHadamardWorkerArgumentContract {
        evidence_line: 2648,
        worker_symbol: "fcn.08031839",
        shell_extent_arg1: "iVar47 + 0x4c",
        shell_metadata_arg2: "iVar47 + 0xa0",
        shell_metadata_arg3: "iVar47 + 0x130",
        shell_scale_arg4: "iStack_d0 + 0x140",
        source_arg5: GxtbKfockRecoveredDescriptor::Var760,
        target_hidden_arg: GxtbKfockRecoveredDescriptor::IStack920,
        prefactor_arg6_literal: "obj.__NLITPACK_1.0.3.a",
        mode_hidden_arg: Some(0),
    };

const GXTB_KFOCK_SHELL_WORKER_CLUSTER2: GxtbKfockShellHadamardWorkerArgumentContract =
    GxtbKfockShellHadamardWorkerArgumentContract {
        evidence_line: 2932,
        worker_symbol: "fcn.08031839",
        shell_extent_arg1: "iVar23 + 0x4c",
        shell_metadata_arg2: "iVar49",
        shell_metadata_arg3: "iVar53",
        shell_scale_arg4: "iVar55 + 0x140",
        source_arg5: GxtbKfockRecoveredDescriptor::IStackB00,
        target_hidden_arg: GxtbKfockRecoveredDescriptor::IStack920,
        prefactor_arg6_literal: "obj.__NLITPACK_1.0.3.a",
        mode_hidden_arg: Some(0),
    };

const GXTB_KFOCK_SHELL_WORKER_CLUSTER3: GxtbKfockShellHadamardWorkerArgumentContract =
    GxtbKfockShellHadamardWorkerArgumentContract {
        evidence_line: 3120,
        worker_symbol: "fcn.08031839",
        shell_extent_arg1: "iVar53 + 0x4c",
        shell_metadata_arg2: "iVar53 + 0xa0",
        shell_metadata_arg3: "iVar53 + 0x130",
        shell_scale_arg4: "iStack_d0 + 0x140",
        source_arg5: GxtbKfockRecoveredDescriptor::IStackAa0,
        target_hidden_arg: GxtbKfockRecoveredDescriptor::IStack920,
        prefactor_arg6_literal: "obj.__NLITPACK_1.0.3.a",
        mode_hidden_arg: Some(0),
    };

/// Recovered `get_kfock` Hadamard cluster from the x64 finite branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockHadamardClusterKind {
    /// x64 `get_kfock` report lines 2648-2682.
    Cluster1,
    /// x64 `get_kfock` report lines 2882-2932.
    Cluster2,
    /// x64 `get_kfock` report lines 3120-3175.
    Cluster3,
}

impl GxtbKfockHadamardClusterKind {
    pub fn helper_order(self) -> &'static [GxtbKfockHadamardOp] {
        match self {
            Self::Cluster1 => &[
                GxtbKfockHadamardOp::Shell,
                GxtbKfockHadamardOp::Atom,
                GxtbKfockHadamardOp::OnsiteFx,
                GxtbKfockHadamardOp::OnsiteRi,
            ],
            Self::Cluster2 => &[
                GxtbKfockHadamardOp::OnsiteFx,
                GxtbKfockHadamardOp::OnsiteRi,
                GxtbKfockHadamardOp::Shell,
            ],
            Self::Cluster3 => &[
                GxtbKfockHadamardOp::Shell,
                GxtbKfockHadamardOp::OnsiteFx,
                GxtbKfockHadamardOp::OnsiteRi,
            ],
        }
    }

    pub fn recovered_call_contract(self) -> &'static [GxtbKfockRecoveredCallContract] {
        match self {
            Self::Cluster1 => &GXTB_KFOCK_CLUSTER1_CONTRACT,
            Self::Cluster2 => &GXTB_KFOCK_CLUSTER2_CONTRACT,
            Self::Cluster3 => &GXTB_KFOCK_CLUSTER3_CONTRACT,
        }
    }

    fn has_helper(self, op: GxtbKfockHadamardOp) -> bool {
        self.helper_order().contains(&op)
    }
}

pub fn gxtb_get_kfock_shell_hadamard_worker_argument_contracts(
) -> GxtbKfockShellHadamardWorkerArgumentContractSet {
    GxtbKfockShellHadamardWorkerArgumentContractSet {
        cluster1: GXTB_KFOCK_SHELL_WORKER_CLUSTER1,
        cluster2: GXTB_KFOCK_SHELL_WORKER_CLUSTER2,
        cluster3: GXTB_KFOCK_SHELL_WORKER_CLUSTER3,
    }
}

/// Select the recovered shell-helper arg4 scale matrix view.
pub fn gxtb_get_kfock_shell_scale_arg4_view<'a>(
    data: &'a [Real],
    input: GxtbKfockShellScaleArg4DescriptorInput,
) -> Result<ArrayView2<'a, Real>> {
    gxtb_get_kfock_hadamard_current_source_view(
        data,
        "g-xTB get_kfock shell scale arg4 descriptor",
        input.base_offset,
        input.shells,
        input.shells,
        input.outer_stride,
        input.inner_stride,
    )
}

fn gxtb_get_kfock_shell_hadamard_worker_argument_contract(
    kind: GxtbKfockHadamardClusterKind,
) -> &'static GxtbKfockShellHadamardWorkerArgumentContract {
    match kind {
        GxtbKfockHadamardClusterKind::Cluster1 => &GXTB_KFOCK_SHELL_WORKER_CLUSTER1,
        GxtbKfockHadamardClusterKind::Cluster2 => &GXTB_KFOCK_SHELL_WORKER_CLUSTER2,
        GxtbKfockHadamardClusterKind::Cluster3 => &GXTB_KFOCK_SHELL_WORKER_CLUSTER3,
    }
}

/// Descriptor-named source matrices for recovered finite `get_kfock` clusters.
///
/// These names intentionally mirror the Rizin stack descriptors in
/// [`GxtbKfockRecoveredDescriptor`]. They let the safe Rust path assemble
/// Hadamard clusters mechanically from reviewed decompile evidence while the
/// upstream source-field producers, including `get_gons`, remain explicit.
#[derive(Debug, Clone, Default)]
pub struct GxtbKfockHadamardDescriptorSources<'a> {
    pub var_760: Option<ArrayView2<'a, Real>>,
    pub i_stack_bc0: Option<ArrayView2<'a, Real>>,
    pub i_stack_b60: Option<ArrayView2<'a, Real>>,
    pub i_stack_b00: Option<ArrayView2<'a, Real>>,
    pub i_stack_aa0: Option<ArrayView2<'a, Real>>,
    pub i_stack_a40: Option<ArrayView2<'a, Real>>,
    pub i_stack_9e0: Option<ArrayView2<'a, Real>>,
}

impl<'a> GxtbKfockHadamardDescriptorSources<'a> {
    fn get(&self, descriptor: GxtbKfockRecoveredDescriptor) -> Option<ArrayView2<'a, Real>> {
        match descriptor {
            GxtbKfockRecoveredDescriptor::Var760 => self.var_760,
            GxtbKfockRecoveredDescriptor::IStackBc0 => self.i_stack_bc0,
            GxtbKfockRecoveredDescriptor::IStackB60 => self.i_stack_b60,
            GxtbKfockRecoveredDescriptor::IStackB00 => self.i_stack_b00,
            GxtbKfockRecoveredDescriptor::IStackAa0 => self.i_stack_aa0,
            GxtbKfockRecoveredDescriptor::IStackA40 => self.i_stack_a40,
            GxtbKfockRecoveredDescriptor::IStack9e0 => self.i_stack_9e0,
            _ => None,
        }
    }
}

/// Recovered descriptor alias group feeding Hadamard-cluster source matrices.
///
/// These aliases come from the x64 finite `get_kfock` decompile around the
/// cluster call sites. They identify only pointer/source equivalence at the
/// descriptor level, not final onsite-RI/BO chemistry labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockHadamardSourceAlias {
    pub descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub source_base: GxtbKfockRecoveredDescriptor,
    pub pointer_expression: &'static str,
    pub evidence_lines: &'static [usize],
}

/// Caller-owned source views for applying the recovered Hadamard alias groups.
#[derive(Debug, Clone, Copy, Default)]
pub struct GxtbKfockHadamardAliasInputs<'a> {
    /// Source descriptor used directly by cluster 1.
    pub var_760: Option<ArrayView2<'a, Real>>,
    /// Current `iStack_d0` slice selected by x64 lines 2863, 2907, and 2921.
    pub cluster2_current_i_stack_d0: Option<ArrayView2<'a, Real>>,
    /// Current `var_4a8` slice selected by x64 lines 3102, 3112, 3144, and 3152.
    pub cluster3_current_var_4a8: Option<ArrayView2<'a, Real>>,
}

/// Recovered descriptor fields for the cluster-2 current `iStack_d0` source.
///
/// The x64 finite `get_kfock` branch computes `iStack_bc0`, `iStack_b60`, and
/// `iStack_b00` as `(var_798h._4_4_ - lower_bound) * stride + base` at lines
/// 2863, 2907, and 2921. The `base` is represented by the start of the caller
/// data slice; all strides are element-normalized, not byte counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockHadamardCluster2SourceDescriptorInput {
    pub outer_index: isize,
    pub outer_lower_bound: isize,
    pub outer_stride: isize,
    pub rows: usize,
    pub cols: usize,
    pub row_stride: isize,
    pub col_stride: isize,
}

/// Recovered descriptor fields for the cluster-3 current `var_4a8` source.
///
/// The x64 finite `get_kfock` branch computes `iStack_aa0`, `iStack_a40`, and
/// `iStack_9e0` as `(var_798h._4_4_ - 1) * stride + base` at lines 3102, 3112,
/// 3144, and 3152. The `base` is represented by the start of the caller data
/// slice; all strides are element-normalized, not byte counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockHadamardCluster3SourceDescriptorInput {
    pub one_based_column: isize,
    pub column_stride: isize,
    pub rows: usize,
    pub cols: usize,
    pub row_stride: isize,
    pub col_stride: isize,
}

/// Recovered descriptor fields for the `fcn.0801667b` current `arg4` slice.
///
/// The worker reads the fixed loop index from `arg6`, subtracts the descriptor
/// lower bound at the same dimension, and scales by that dimension stride before
/// applying the square matrix update recovered from the worker body. The
/// descriptor base is represented by the start of the caller data slice; the
/// caller still owns extracting these fields from the Fortran descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockPostCluster3WorkerSliceDescriptorInput {
    pub fixed_index: isize,
    pub fixed_lower_bound: isize,
    pub fixed_stride: isize,
    pub dimension: usize,
    pub row_stride: isize,
    pub col_stride: isize,
}

/// Recovered x64 descriptor fields needed to select the `fcn.0801667b` slice.
///
/// The worker body reads the current matrix extent from the caller context and
/// uses the descriptor fields at `arg4 + 0x400`, `arg4 + 0x418`, and
/// `arg4 + 0x420` for the second-dimension byte stride, fixed-dimension byte
/// stride, and fixed-dimension lower bound. The descriptor base pointer at
/// `arg4 + 0x3b0` is represented by the start of the caller data slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockPostCluster3WorkerX64DescriptorFields {
    pub extent: usize,
    pub second_dim_stride_bytes: isize,
    pub fixed_dim_lower_bound: isize,
    pub fixed_dim_stride_bytes: isize,
}

/// Select the current cluster-2 `iStack_d0` matrix view using recovered x64 arithmetic.
pub fn gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_view<'a>(
    data: &'a [Real],
    input: GxtbKfockHadamardCluster2SourceDescriptorInput,
) -> Result<ArrayView2<'a, Real>> {
    let base_offset = gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_base_offset(input)?;

    gxtb_get_kfock_hadamard_current_source_view(
        data,
        "g-xTB get_kfock cluster-2 iStack_d0 current source",
        base_offset,
        input.rows,
        input.cols,
        input.row_stride,
        input.col_stride,
    )
}

fn gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_view_mut<'a>(
    data: &'a mut [Real],
    input: GxtbKfockHadamardCluster2SourceDescriptorInput,
) -> Result<ArrayViewMut2<'a, Real>> {
    let base_offset = gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_base_offset(input)?;
    gxtb_get_kfock_hadamard_current_source_view_mut(
        data,
        "g-xTB get_kfock cluster-2 iStack_d0 current source",
        base_offset,
        input.rows,
        input.cols,
        input.row_stride,
        input.col_stride,
    )
}

fn gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_base_offset(
    input: GxtbKfockHadamardCluster2SourceDescriptorInput,
) -> Result<usize> {
    if input.outer_stride <= 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-2 iStack_d0 outer stride must be positive, got {}",
            input.outer_stride
        )));
    }
    let outer_delta = input
        .outer_index
        .checked_sub(input.outer_lower_bound)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock cluster-2 iStack_d0 outer index overflow: {} - {}",
                input.outer_index, input.outer_lower_bound
            ))
        })?;
    if outer_delta < 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-2 iStack_d0 outer index {} is below lower bound {}",
            input.outer_index, input.outer_lower_bound
        )));
    }
    let base_offset = outer_delta.checked_mul(input.outer_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-2 iStack_d0 source offset overflow: {outer_delta} * {}",
            input.outer_stride
        ))
    })?;
    checked_nonnegative_descriptor_value(
        "g-xTB get_kfock cluster-2 iStack_d0 source offset",
        base_offset,
    )
}

/// Select the current cluster-3 `var_4a8` matrix view using recovered x64 arithmetic.
pub fn gxtb_get_kfock_hadamard_cluster3_current_var4a8_view<'a>(
    data: &'a [Real],
    input: GxtbKfockHadamardCluster3SourceDescriptorInput,
) -> Result<ArrayView2<'a, Real>> {
    if input.one_based_column <= 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-3 var_4a8 column must be one-based and positive, got {}",
            input.one_based_column
        )));
    }
    if input.column_stride <= 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-3 var_4a8 column stride must be positive, got {}",
            input.column_stride
        )));
    }
    let column_delta = input.one_based_column.checked_sub(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-3 var_4a8 column index overflow: {} - 1",
            input.one_based_column
        ))
    })?;
    let base_offset = column_delta
        .checked_mul(input.column_stride)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock cluster-3 var_4a8 source offset overflow: {column_delta} * {}",
                input.column_stride
            ))
        })?;
    let base_offset = checked_nonnegative_descriptor_value(
        "g-xTB get_kfock cluster-3 var_4a8 source offset",
        base_offset,
    )?;

    gxtb_get_kfock_hadamard_current_source_view(
        data,
        "g-xTB get_kfock cluster-3 var_4a8 current source",
        base_offset,
        input.rows,
        input.cols,
        input.row_stride,
        input.col_stride,
    )
}

/// Select the mutable current `arg4` matrix slice consumed by `fcn.0801667b`.
pub fn gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut<'a>(
    data: &'a mut [Real],
    input: GxtbKfockPostCluster3WorkerSliceDescriptorInput,
) -> Result<ArrayViewMut2<'a, Real>> {
    let base_offset = gxtb_get_kfock_post_cluster3_worker_current_slice_base_offset(input)?;
    gxtb_get_kfock_hadamard_current_source_view_mut(
        data,
        "g-xTB fcn.0801667b current arg4 slice",
        base_offset,
        input.dimension,
        input.dimension,
        input.row_stride,
        input.col_stride,
    )
}

/// Lower recovered x64 byte-stride descriptor fields into the explicit slice selector.
pub fn gxtb_get_kfock_post_cluster3_worker_current_slice_descriptor_from_x64_fields(
    fixed_index: isize,
    fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
) -> Result<GxtbKfockPostCluster3WorkerSliceDescriptorInput> {
    if fields.extent == 0 {
        return Err(Error::InvalidInput(
            "g-xTB fcn.0801667b x64 descriptor extent must be nonzero".to_string(),
        ));
    }
    let col_stride = checked_real_byte_stride_to_element_stride(
        "g-xTB fcn.0801667b x64 descriptor 0x400 second-dimension stride",
        fields.second_dim_stride_bytes,
    )?;
    let fixed_stride = checked_real_byte_stride_to_element_stride(
        "g-xTB fcn.0801667b x64 descriptor 0x418 fixed-dimension stride",
        fields.fixed_dim_stride_bytes,
    )?;

    Ok(GxtbKfockPostCluster3WorkerSliceDescriptorInput {
        fixed_index,
        fixed_lower_bound: fields.fixed_dim_lower_bound,
        fixed_stride,
        dimension: fields.extent,
        row_stride: 1,
        col_stride,
    })
}

/// Apply the recovered `fcn.0801667b` update from x64 descriptor fields.
pub fn gxtb_get_kfock_post_cluster3_worker_update_from_x64_descriptor_fields(
    data: &mut [Real],
    fixed_index: isize,
    fields: GxtbKfockPostCluster3WorkerX64DescriptorFields,
    worker_scale: Real,
) -> Result<()> {
    let descriptor = gxtb_get_kfock_post_cluster3_worker_current_slice_descriptor_from_x64_fields(
        fixed_index,
        fields,
    )?;
    let current_slice =
        gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(data, descriptor)?;
    gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(current_slice, worker_scale)
}

fn gxtb_get_kfock_post_cluster3_worker_current_slice_base_offset(
    input: GxtbKfockPostCluster3WorkerSliceDescriptorInput,
) -> Result<usize> {
    if input.fixed_stride <= 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.0801667b fixed-index stride must be positive, got {}",
            input.fixed_stride
        )));
    }
    let fixed_delta = input
        .fixed_index
        .checked_sub(input.fixed_lower_bound)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB fcn.0801667b fixed-index overflow: {} - {}",
                input.fixed_index, input.fixed_lower_bound
            ))
        })?;
    if fixed_delta < 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.0801667b fixed index {} is below lower bound {}",
            input.fixed_index, input.fixed_lower_bound
        )));
    }
    let base_offset = fixed_delta.checked_mul(input.fixed_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.0801667b current slice offset overflow: {fixed_delta} * {}",
            input.fixed_stride
        ))
    })?;
    checked_nonnegative_descriptor_value("g-xTB fcn.0801667b current slice offset", base_offset)
}

/// Apply the recovered post-cluster2 copy/reset source update.
///
/// Immediately after the x64 cluster-2 Hadamard helpers, lines after 2932 copy
/// the current `iStack_920` matrix into the selected current `iStack_d0` source
/// descriptor. The following loop zeroes `iStack_920` before cluster 3 uses its
/// own current `var_4a8` source. This helper ports that data-movement boundary
/// only; the chemistry labels for the copied matrix remain owned by the
/// surrounding recovered source chain.
pub fn gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero(
    i_stack_d0_data: &mut [Real],
    descriptor: GxtbKfockHadamardCluster2SourceDescriptorInput,
    i_stack_920: &mut Array2<Real>,
) -> Result<()> {
    if i_stack_920.dim() != (descriptor.rows, descriptor.cols) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock post-cluster2 copy needs iStack_920 shape {:?}, got {:?}",
            (descriptor.rows, descriptor.cols),
            i_stack_920.dim()
        )));
    }
    for ((row, col), &value) in i_stack_920.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock post-cluster2 iStack_920 source ({row},{col}) must be finite, got {value}"
            )));
        }
    }

    let mut target =
        gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_view_mut(i_stack_d0_data, descriptor)?;
    for ((row, col), &value) in i_stack_920.indexed_iter() {
        target[[row, col]] = value;
    }
    i_stack_920.fill(0.0);
    Ok(())
}

/// Build Hadamard alias inputs from recovered pre-worker and current-source descriptors.
///
/// This is the first bridge that consumes the late cluster-2/cluster-3 pointer
/// arithmetic directly. It still routes through
/// [`gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage`], so the
/// recovered `var_760` shape remains the single contract for the three source
/// matrices before any Hadamard AO writeback can happen.
pub fn gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage_and_current_source_descriptors<
    'a,
>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    cluster2_i_stack_d0_data: &'a [Real],
    cluster2_input: GxtbKfockHadamardCluster2SourceDescriptorInput,
    cluster3_var_4a8_data: &'a [Real],
    cluster3_input: GxtbKfockHadamardCluster3SourceDescriptorInput,
) -> Result<GxtbKfockHadamardAliasInputs<'a>> {
    let cluster2_current_i_stack_d0 = gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_view(
        cluster2_i_stack_d0_data,
        cluster2_input,
    )?;
    let cluster3_current_var_4a8 = gxtb_get_kfock_hadamard_cluster3_current_var4a8_view(
        cluster3_var_4a8_data,
        cluster3_input,
    )?;
    gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage(
        stage,
        cluster2_current_i_stack_d0,
        cluster3_current_var_4a8,
    )
}

fn gxtb_get_kfock_hadamard_current_source_view<'a>(
    data: &'a [Real],
    label: &str,
    base_offset: usize,
    rows: usize,
    cols: usize,
    row_stride: isize,
    col_stride: isize,
) -> Result<ArrayView2<'a, Real>> {
    if rows == 0 || cols == 0 {
        return Err(Error::InvalidInput(format!(
            "{label} dimensions must be nonzero, got {rows}x{cols}"
        )));
    }
    let row_stride = checked_positive_descriptor_value(&format!("{label} row stride"), row_stride)?;
    let col_stride =
        checked_positive_descriptor_value(&format!("{label} column stride"), col_stride)?;
    let max_row_offset = (rows - 1).checked_mul(row_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{label} row offset overflow: {} * {row_stride}",
            rows - 1
        ))
    })?;
    let max_col_offset = (cols - 1).checked_mul(col_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{label} column offset overflow: {} * {col_stride}",
            cols - 1
        ))
    })?;
    let max_offset = base_offset
        .checked_add(max_row_offset)
        .and_then(|value| value.checked_add(max_col_offset))
        .ok_or_else(|| Error::InvalidInput(format!("{label} max offset overflow")))?;
    if max_offset >= data.len() {
        return Err(Error::InvalidInput(format!(
            "{label} view reaches element {max_offset}, outside data length {}",
            data.len()
        )));
    }

    ArrayView2::from_shape(
        (rows, cols).strides((row_stride, col_stride)),
        &data[base_offset..],
    )
    .map_err(|err| Error::InvalidInput(format!("{label} shape is invalid: {err}")))
}

fn gxtb_get_kfock_hadamard_current_source_view_mut<'a>(
    data: &'a mut [Real],
    label: &str,
    base_offset: usize,
    rows: usize,
    cols: usize,
    row_stride: isize,
    col_stride: isize,
) -> Result<ArrayViewMut2<'a, Real>> {
    if rows == 0 || cols == 0 {
        return Err(Error::InvalidInput(format!(
            "{label} dimensions must be nonzero, got {rows}x{cols}"
        )));
    }
    let row_stride = checked_positive_descriptor_value(&format!("{label} row stride"), row_stride)?;
    let col_stride =
        checked_positive_descriptor_value(&format!("{label} column stride"), col_stride)?;
    let max_row_offset = (rows - 1).checked_mul(row_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{label} row offset overflow: {} * {row_stride}",
            rows - 1
        ))
    })?;
    let max_col_offset = (cols - 1).checked_mul(col_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{label} column offset overflow: {} * {col_stride}",
            cols - 1
        ))
    })?;
    let max_offset = base_offset
        .checked_add(max_row_offset)
        .and_then(|value| value.checked_add(max_col_offset))
        .ok_or_else(|| Error::InvalidInput(format!("{label} max offset overflow")))?;
    if max_offset >= data.len() {
        return Err(Error::InvalidInput(format!(
            "{label} view reaches element {max_offset}, outside data length {}",
            data.len()
        )));
    }

    ArrayViewMut2::from_shape(
        (rows, cols).strides((row_stride, col_stride)),
        &mut data[base_offset..],
    )
    .map_err(|err| Error::InvalidInput(format!("{label} mutable shape is invalid: {err}")))
}

fn checked_nonnegative_descriptor_value(label: &str, value: isize) -> Result<usize> {
    if value < 0 {
        return Err(Error::InvalidInput(format!(
            "{label} must be nonnegative, got {value}"
        )));
    }
    Ok(value as usize)
}

fn checked_positive_descriptor_value(label: &str, value: isize) -> Result<usize> {
    if value <= 0 {
        return Err(Error::InvalidInput(format!(
            "{label} must be positive, got {value}"
        )));
    }
    Ok(value as usize)
}

fn checked_real_byte_stride_to_element_stride(label: &str, byte_stride: isize) -> Result<isize> {
    if byte_stride <= 0 {
        return Err(Error::InvalidInput(format!(
            "{label} must be positive, got {byte_stride}"
        )));
    }
    let real_size = isize::try_from(std::mem::size_of::<Real>())
        .map_err(|_| Error::InvalidInput("Real byte size exceeds isize range".to_string()))?;
    if byte_stride % real_size != 0 {
        return Err(Error::InvalidInput(format!(
            "{label} must be a multiple of sizeof(Real)={real_size}, got {byte_stride}"
        )));
    }
    Ok(byte_stride / real_size)
}

const GXTB_KFOCK_CLUSTER2_SOURCE_ALIAS_DESCRIPTORS: [GxtbKfockRecoveredDescriptor; 3] = [
    GxtbKfockRecoveredDescriptor::IStackBc0,
    GxtbKfockRecoveredDescriptor::IStackB60,
    GxtbKfockRecoveredDescriptor::IStackB00,
];

const GXTB_KFOCK_CLUSTER3_SOURCE_ALIAS_DESCRIPTORS: [GxtbKfockRecoveredDescriptor; 3] = [
    GxtbKfockRecoveredDescriptor::IStackAa0,
    GxtbKfockRecoveredDescriptor::IStackA40,
    GxtbKfockRecoveredDescriptor::IStack9e0,
];

const GXTB_KFOCK_CLUSTER2_SOURCE_ALIAS_LINES: [usize; 3] = [2863, 2907, 2921];
const GXTB_KFOCK_CLUSTER3_SOURCE_ALIAS_LINES: [usize; 4] = [3102, 3112, 3144, 3152];

const GXTB_KFOCK_HADAMARD_SOURCE_ALIASES: [GxtbKfockHadamardSourceAlias; 2] = [
    GxtbKfockHadamardSourceAlias {
        descriptors: &GXTB_KFOCK_CLUSTER2_SOURCE_ALIAS_DESCRIPTORS,
        source_base: GxtbKfockRecoveredDescriptor::IStackD0,
        pointer_expression: "(loop_index - lower_bound) * stride + base",
        evidence_lines: &GXTB_KFOCK_CLUSTER2_SOURCE_ALIAS_LINES,
    },
    GxtbKfockHadamardSourceAlias {
        descriptors: &GXTB_KFOCK_CLUSTER3_SOURCE_ALIAS_DESCRIPTORS,
        source_base: GxtbKfockRecoveredDescriptor::Var4A8,
        pointer_expression: "(loop_index - 1) * stride + base",
        evidence_lines: &GXTB_KFOCK_CLUSTER3_SOURCE_ALIAS_LINES,
    },
];

/// Recovered source-alias groups feeding finite `get_kfock` Hadamard clusters.
pub fn gxtb_get_kfock_hadamard_source_aliases() -> &'static [GxtbKfockHadamardSourceAlias] {
    &GXTB_KFOCK_HADAMARD_SOURCE_ALIASES
}

/// Populate descriptor-named Hadamard sources from recovered alias groups.
///
/// The decompiled finite branch computes cluster-2 descriptors `iStack_bc0`,
/// `iStack_b60`, and `iStack_b00` from the same current `iStack_d0` slice.
/// Cluster-3 descriptors `iStack_aa0`, `iStack_a40`, and `iStack_9e0` likewise
/// point at the same current `var_4a8` slice. This helper ports only that
/// descriptor aliasing so callers can feed the existing cluster builder without
/// duplicating the mapping.
pub fn gxtb_get_kfock_hadamard_descriptor_sources_from_recovered_aliases<'a>(
    inputs: GxtbKfockHadamardAliasInputs<'a>,
) -> GxtbKfockHadamardDescriptorSources<'a> {
    GxtbKfockHadamardDescriptorSources {
        var_760: inputs.var_760,
        i_stack_bc0: inputs.cluster2_current_i_stack_d0,
        i_stack_b60: inputs.cluster2_current_i_stack_d0,
        i_stack_b00: inputs.cluster2_current_i_stack_d0,
        i_stack_aa0: inputs.cluster3_current_var_4a8,
        i_stack_a40: inputs.cluster3_current_var_4a8,
        i_stack_9e0: inputs.cluster3_current_var_4a8,
    }
}

/// Scale tensors and prefactors used when assembling recovered Hadamard clusters.
///
/// The x64 call contract fixes which helper is called and which descriptor is
/// its source. This struct keeps the numerical scale arrays and prefactors
/// explicit because some literal selectors still need final chemistry assignment
/// before full `get_kfock` parity can be claimed.
#[derive(Debug, Clone)]
pub struct GxtbKfockHadamardScaleInputs<'a> {
    pub shell_scale: ArrayView2<'a, Real>,
    pub atom_scale: ArrayView2<'a, Real>,
    pub onsite_fx_tensor: ArrayView4<'a, Real>,
    pub onsite_ri_tensor: ArrayView4<'a, Real>,
    pub shell_prefactor: Real,
    pub atom_prefactor: Real,
    pub onsite_fx_prefactor: Real,
    pub onsite_ri_prefactor: Real,
}

/// Scale and tensor views before recovered x64 literal prefactors are applied.
#[derive(Debug, Clone)]
pub struct GxtbKfockHadamardScaleViews<'a> {
    pub shell_scale: ArrayView2<'a, Real>,
    pub atom_scale: ArrayView2<'a, Real>,
    pub onsite_fx_tensor: ArrayView4<'a, Real>,
    pub onsite_ri_tensor: ArrayView4<'a, Real>,
}

/// Table-backed cluster-1 scale fields with unresolved shell-scale input.
///
/// The reviewed `get_kfock` cluster-1 calls read BO, onsite-FX, and onsite-RI
/// scales from the primary exchange object as `iVar43 + 0x350`,
/// `iVar43 + 0x1a0`, and `iVar43 + 0x290`. Those slots have existing
/// table-backed Rust builders. The shell scale is passed as visible arg4
/// `iStack_d0 + 0x140` and remains explicit because that descriptor is current
/// workspace state, while visible arg1 `iVar47 + 0x4c` is only the shell
/// extent descriptor for `fcn.08031839`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockCluster1ScaleFields {
    pub atom_bocorr_0x350: Array2<Real>,
    pub onsite_fx_0x1a0: Array4<Real>,
    pub onsite_ri_0x290: Array4<Real>,
}

impl GxtbKfockCluster1ScaleFields {
    /// Build known cluster-1 scale slots from recovered g-xTB tables.
    pub fn from_gxtb_tables(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let fields = Self {
            atom_bocorr_0x350: gxtb_bocorr_damping_matrix_from_tables(structure)?,
            onsite_fx_0x1a0: gxtb_fock_onsite_fx_scaling_tensor_from_tables(structure, basis)?,
            onsite_ri_0x290: gxtb_fock_onsite_ri_scaling_tensor_from_tables(basis)?,
        };
        fields.validate_against_basis(basis)?;
        Ok(fields)
    }

    /// Return cluster-1 scale views, keeping shell-scale arg4 `0x140` explicit.
    pub fn cluster1_scale_views<'a>(
        &'a self,
        basis: &BasisSet,
        shell_scale_0x140: ArrayView2<'a, Real>,
    ) -> Result<GxtbKfockHadamardScaleViews<'a>> {
        self.validate_against_basis(basis)?;
        if shell_scale_0x140.dim() != (basis.nsh, basis.nsh) {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 shell scale arg4 slot 0x140 must have shape ({}, {}), got {:?}",
                basis.nsh,
                basis.nsh,
                shell_scale_0x140.dim()
            )));
        }
        Ok(GxtbKfockHadamardScaleViews {
            shell_scale: shell_scale_0x140,
            atom_scale: self.atom_bocorr_0x350.view(),
            onsite_fx_tensor: self.onsite_fx_0x1a0.view(),
            onsite_ri_tensor: self.onsite_ri_0x290.view(),
        })
    }

    /// Attach recovered cluster-1 x64 literal prefactors to the known scale slots.
    pub fn cluster1_scale_inputs_from_recovered_literals<'a>(
        &'a self,
        basis: &BasisSet,
        shell_scale_0x140: ArrayView2<'a, Real>,
    ) -> Result<GxtbKfockHadamardScaleInputs<'a>> {
        let views = self.cluster1_scale_views(basis, shell_scale_0x140)?;
        Ok(gxtb_get_kfock_hadamard_recovered_literal_prefactors()
            .cluster1
            .with_scale_views(views))
    }

    fn validate_against_basis(&self, basis: &BasisSet) -> Result<()> {
        let (max_shells, nat) =
            validate_gxtb_fock_atom_shell_basis(basis, "cluster-1 scale fields")?;
        if self.atom_bocorr_0x350.dim() != (nat, nat) {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 BO scale slot 0x350 must have shape ({nat}, {nat}), got {:?}",
                self.atom_bocorr_0x350.dim()
            )));
        }
        let expected_tensor_shape = (max_shells, max_shells, nat, nat);
        if self.onsite_fx_0x1a0.dim() != expected_tensor_shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 onsite-FX tensor slot 0x1a0 must have shape {:?}, got {:?}",
                expected_tensor_shape,
                self.onsite_fx_0x1a0.dim()
            )));
        }
        if self.onsite_ri_0x290.dim() != expected_tensor_shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 onsite-RI tensor slot 0x290 must have shape {:?}, got {:?}",
                expected_tensor_shape,
                self.onsite_ri_0x290.dim()
            )));
        }
        Ok(())
    }
}

/// Recovered literal prefactors for one `get_kfock` Hadamard cluster.
///
/// These values come from the x64 `src_tblite_exchange_fock.f90.o` rodata
/// entries referenced by the helper calls:
/// `__NLITPACK_1.0.3.a = 1.0`, `__NLITPACK_2.0.3.a = -4.0`,
/// `__NLITPACK_0.0.3.a = 0.5`, and `__NLITPACK_4.0.3.a = -2.0`.
/// Cluster-1 onsite-FX also passes `__NLITPACK_3.0.3.a = -1` as a recovered
/// integer selector; it is tracked here as selector metadata, not as a `Real`
/// multiplier for the safe AO helper.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockHadamardLiteralPrefactors {
    pub shell_prefactor: Real,
    pub atom_prefactor: Option<Real>,
    pub onsite_fx_prefactor: Real,
    pub onsite_ri_prefactor: Real,
    pub onsite_fx_aux_selector: Option<i32>,
}

impl GxtbKfockHadamardLiteralPrefactors {
    fn with_scale_views<'a>(
        self,
        views: GxtbKfockHadamardScaleViews<'a>,
    ) -> GxtbKfockHadamardScaleInputs<'a> {
        GxtbKfockHadamardScaleInputs {
            shell_scale: views.shell_scale,
            atom_scale: views.atom_scale,
            onsite_fx_tensor: views.onsite_fx_tensor,
            onsite_ri_tensor: views.onsite_ri_tensor,
            shell_prefactor: self.shell_prefactor,
            atom_prefactor: self.atom_prefactor.unwrap_or(0.0),
            onsite_fx_prefactor: self.onsite_fx_prefactor,
            onsite_ri_prefactor: self.onsite_ri_prefactor,
        }
    }
}

/// Recovered literal-prefactor set for the three finite `get_kfock` clusters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockHadamardClusterLiteralPrefactorSet {
    pub cluster1: GxtbKfockHadamardLiteralPrefactors,
    pub cluster2: GxtbKfockHadamardLiteralPrefactors,
    pub cluster3: GxtbKfockHadamardLiteralPrefactors,
}

/// Return x64 literal Hadamard prefactors recovered from `get_kfock`.
///
/// Evidence anchors:
/// - cluster 1: `0x0801539b`, `0x08015418`, `0x08015445`,
///   `0x08015453`, and `0x080154a0`.
/// - cluster 2: `0x08015998`, `0x080159d9`, and `0x08015b28`.
/// - cluster 3: `0x08015fea`, `0x0801607c`, and `0x080160dd`.
pub fn gxtb_get_kfock_hadamard_recovered_literal_prefactors(
) -> GxtbKfockHadamardClusterLiteralPrefactorSet {
    GxtbKfockHadamardClusterLiteralPrefactorSet {
        cluster1: GxtbKfockHadamardLiteralPrefactors {
            shell_prefactor: 1.0,
            atom_prefactor: Some(-4.0),
            onsite_fx_prefactor: 0.5,
            onsite_ri_prefactor: -2.0,
            onsite_fx_aux_selector: Some(-1),
        },
        cluster2: GxtbKfockHadamardLiteralPrefactors {
            shell_prefactor: 1.0,
            atom_prefactor: None,
            onsite_fx_prefactor: 0.5,
            onsite_ri_prefactor: -2.0,
            onsite_fx_aux_selector: None,
        },
        cluster3: GxtbKfockHadamardLiteralPrefactors {
            shell_prefactor: 1.0,
            atom_prefactor: None,
            onsite_fx_prefactor: 0.5,
            onsite_ri_prefactor: -2.0,
            onsite_fx_aux_selector: None,
        },
    }
}

/// Decompiled object/source labels for one cluster's scale and tensor inputs.
///
/// These labels are recovered x64 expressions such as `iVar43 + 0x1a0` or
/// `iVar28`. They are deliberately separate from the ndarray views because the
/// safe Rust test fixtures can reuse arrays while still checking that future
/// source-producer wiring names the same binary object source as the reviewed
/// `get_kfock` slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GxtbKfockHadamardScaleSourceLabels {
    pub shell_scale: Option<&'static str>,
    pub atom_scale: Option<&'static str>,
    pub onsite_fx_tensor: Option<&'static str>,
    pub onsite_ri_tensor: Option<&'static str>,
}

/// Per-cluster recovered source labels for the Hadamard scale/tensor views.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockHadamardClusterScaleSourceLabelSet {
    pub cluster1: GxtbKfockHadamardScaleSourceLabels,
    pub cluster2: GxtbKfockHadamardScaleSourceLabels,
    pub cluster3: GxtbKfockHadamardScaleSourceLabels,
}

impl GxtbKfockHadamardClusterScaleSourceLabelSet {
    fn get(&self, kind: GxtbKfockHadamardClusterKind) -> &GxtbKfockHadamardScaleSourceLabels {
        match kind {
            GxtbKfockHadamardClusterKind::Cluster1 => &self.cluster1,
            GxtbKfockHadamardClusterKind::Cluster2 => &self.cluster2,
            GxtbKfockHadamardClusterKind::Cluster3 => &self.cluster3,
        }
    }
}

/// Per-cluster scale/tensor sources for recovered `get_kfock` Hadamard helpers.
///
/// The x64 finite branch does not use one shared hidden helper object for every
/// Hadamard cluster: cluster 1 reads the primary exchange object, cluster 2
/// reads the current `iStack_d0`/secondary object family, and cluster 3 reads
/// the current `var_4a8`/tertiary object family. Keeping those scale views
/// separate is required before the decompiled producer chain can be wired
/// without collapsing distinct onsite-FX/onsite-RI sources into one tensor.
#[derive(Debug, Clone)]
pub struct GxtbKfockHadamardClusterScaleSet<'a> {
    pub cluster1: GxtbKfockHadamardScaleInputs<'a>,
    pub cluster2: GxtbKfockHadamardScaleInputs<'a>,
    pub cluster3: GxtbKfockHadamardScaleInputs<'a>,
}

impl<'a> GxtbKfockHadamardClusterScaleSet<'a> {
    /// Reproduce the older collapsed call path when all clusters share scales.
    pub fn from_shared(scales: &GxtbKfockHadamardScaleInputs<'a>) -> Self {
        Self {
            cluster1: scales.clone(),
            cluster2: scales.clone(),
            cluster3: scales.clone(),
        }
    }

    /// Attach recovered x64 literal prefactors to per-cluster scale views.
    pub fn from_recovered_literal_prefactors(
        cluster1: GxtbKfockHadamardScaleViews<'a>,
        cluster2: GxtbKfockHadamardScaleViews<'a>,
        cluster3: GxtbKfockHadamardScaleViews<'a>,
    ) -> Self {
        let prefactors = gxtb_get_kfock_hadamard_recovered_literal_prefactors();
        Self {
            cluster1: prefactors.cluster1.with_scale_views(cluster1),
            cluster2: prefactors.cluster2.with_scale_views(cluster2),
            cluster3: prefactors.cluster3.with_scale_views(cluster3),
        }
    }

    fn get(&self, kind: GxtbKfockHadamardClusterKind) -> &GxtbKfockHadamardScaleInputs<'a> {
        match kind {
            GxtbKfockHadamardClusterKind::Cluster1 => &self.cluster1,
            GxtbKfockHadamardClusterKind::Cluster2 => &self.cluster2,
            GxtbKfockHadamardClusterKind::Cluster3 => &self.cluster3,
        }
    }
}

/// Return the reviewed x64 object expressions expected for Hadamard scale sources.
///
/// This is derived from `GxtbKfockRecoveredCallContract::object_expression` so
/// tests and future wiring can compare source labels mechanically against the
/// same contracts that drive helper order and descriptor routing.
pub fn gxtb_get_kfock_hadamard_recovered_scale_source_labels(
) -> GxtbKfockHadamardClusterScaleSourceLabelSet {
    GxtbKfockHadamardClusterScaleSourceLabelSet {
        cluster1: gxtb_kfock_hadamard_scale_source_labels_from_contract(
            GxtbKfockHadamardClusterKind::Cluster1,
        ),
        cluster2: gxtb_kfock_hadamard_scale_source_labels_from_contract(
            GxtbKfockHadamardClusterKind::Cluster2,
        ),
        cluster3: gxtb_kfock_hadamard_scale_source_labels_from_contract(
            GxtbKfockHadamardClusterKind::Cluster3,
        ),
    }
}

fn gxtb_kfock_hadamard_scale_source_labels_from_contract(
    kind: GxtbKfockHadamardClusterKind,
) -> GxtbKfockHadamardScaleSourceLabels {
    let mut labels = GxtbKfockHadamardScaleSourceLabels::default();
    for call in kind.recovered_call_contract() {
        match call.op {
            GxtbKfockHadamardOp::Shell => {
                labels.shell_scale = Some(
                    gxtb_get_kfock_shell_hadamard_worker_argument_contract(kind).shell_scale_arg4,
                )
            }
            GxtbKfockHadamardOp::Atom => labels.atom_scale = call.object_expression,
            GxtbKfockHadamardOp::OnsiteFx => labels.onsite_fx_tensor = call.object_expression,
            GxtbKfockHadamardOp::OnsiteRi => labels.onsite_ri_tensor = call.object_expression,
        }
    }
    labels
}

/// Validate caller-provided scale/tensor source labels against recovered x64 evidence.
pub fn gxtb_validate_kfock_hadamard_scale_source_labels(
    kind: GxtbKfockHadamardClusterKind,
    labels: &GxtbKfockHadamardScaleSourceLabels,
) -> Result<()> {
    let expected = gxtb_kfock_hadamard_scale_source_labels_from_contract(kind);
    validate_kfock_hadamard_scale_source_label(
        kind,
        "shell_scale",
        expected.shell_scale,
        labels.shell_scale,
    )?;
    validate_kfock_hadamard_scale_source_label(
        kind,
        "atom_scale",
        expected.atom_scale,
        labels.atom_scale,
    )?;
    validate_kfock_hadamard_scale_source_label(
        kind,
        "onsite_fx_tensor",
        expected.onsite_fx_tensor,
        labels.onsite_fx_tensor,
    )?;
    validate_kfock_hadamard_scale_source_label(
        kind,
        "onsite_ri_tensor",
        expected.onsite_ri_tensor,
        labels.onsite_ri_tensor,
    )?;
    Ok(())
}

fn validate_kfock_hadamard_scale_source_label(
    kind: GxtbKfockHadamardClusterKind,
    field: &str,
    expected: Option<&'static str>,
    actual: Option<&'static str>,
) -> Result<()> {
    if expected == actual {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "g-xTB get_kfock {:?} {field} source-label mismatch: expected {:?}, got {:?}",
        kind, expected, actual
    )))
}

#[derive(Debug, Clone)]
pub struct GxtbKfockShellHadamardTerm<'a> {
    pub source: ArrayView2<'a, Real>,
    pub scale: ArrayView2<'a, Real>,
    pub prefactor: Real,
}

#[derive(Debug, Clone)]
pub struct GxtbKfockAtomHadamardTerm<'a> {
    pub source: ArrayView2<'a, Real>,
    pub scale: ArrayView2<'a, Real>,
    pub prefactor: Real,
}

#[derive(Debug, Clone)]
pub struct GxtbKfockTensorHadamardTerm<'a> {
    pub source: ArrayView2<'a, Real>,
    pub tensor: ArrayView4<'a, Real>,
    pub prefactor: Real,
}

#[derive(Debug, Clone)]
pub struct GxtbKfockHadamardCluster<'a> {
    pub kind: GxtbKfockHadamardClusterKind,
    pub shell: Option<GxtbKfockShellHadamardTerm<'a>>,
    pub atom: Option<GxtbKfockAtomHadamardTerm<'a>>,
    pub onsite_fx: Option<GxtbKfockTensorHadamardTerm<'a>>,
    pub onsite_ri: Option<GxtbKfockTensorHadamardTerm<'a>>,
}

/// Assemble a Hadamard cluster from recovered descriptor-named source matrices.
///
/// This is the safe Rust bridge between the decompiled cluster contract and the
/// existing AO-block helper implementations. It does not resolve final
/// BO/onsite-RI chemistry labels; callers must still provide the source
/// workspaces and scale tensors corresponding to the recovered descriptors.
pub fn gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors<'a>(
    kind: GxtbKfockHadamardClusterKind,
    sources: &GxtbKfockHadamardDescriptorSources<'a>,
    scales: &GxtbKfockHadamardScaleInputs<'a>,
) -> Result<GxtbKfockHadamardCluster<'a>> {
    let mut cluster = GxtbKfockHadamardCluster {
        kind,
        shell: None,
        atom: None,
        onsite_fx: None,
        onsite_ri: None,
    };

    for call in kind.recovered_call_contract() {
        let descriptor = call.source.ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock {:?} {:?} call is missing recovered source descriptor",
                kind, call.op
            ))
        })?;
        let source = sources.get(descriptor).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock {:?} {:?} needs recovered source descriptor {:?}",
                kind, call.op, descriptor
            ))
        })?;

        match call.op {
            GxtbKfockHadamardOp::Shell => {
                cluster.shell = Some(GxtbKfockShellHadamardTerm {
                    source,
                    scale: scales.shell_scale,
                    prefactor: scales.shell_prefactor,
                });
            }
            GxtbKfockHadamardOp::Atom => {
                cluster.atom = Some(GxtbKfockAtomHadamardTerm {
                    source,
                    scale: scales.atom_scale,
                    prefactor: scales.atom_prefactor,
                });
            }
            GxtbKfockHadamardOp::OnsiteFx => {
                cluster.onsite_fx = Some(GxtbKfockTensorHadamardTerm {
                    source,
                    tensor: scales.onsite_fx_tensor,
                    prefactor: scales.onsite_fx_prefactor,
                });
            }
            GxtbKfockHadamardOp::OnsiteRi => {
                cluster.onsite_ri = Some(GxtbKfockTensorHadamardTerm {
                    source,
                    tensor: scales.onsite_ri_tensor,
                    prefactor: scales.onsite_ri_prefactor,
                });
            }
        }
    }

    validate_gxtb_get_kfock_hadamard_cluster(&cluster)?;
    Ok(cluster)
}

/// Assemble and apply one recovered `get_kfock` Hadamard cluster.
///
/// This is the direct production boundary for the descriptor-driven recovered
/// helper clusters. Default SCC exchange still multiplies this family by
/// [`GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE`] until the
/// upstream source-producer descriptors are fully wired, but the finite AO
/// update itself is implemented and tested here.
pub fn gxtb_get_kfock_hadamard_cluster_add_from_recovered_descriptors<'a>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    kind: GxtbKfockHadamardClusterKind,
    sources: &GxtbKfockHadamardDescriptorSources<'a>,
    scales: &GxtbKfockHadamardScaleInputs<'a>,
) -> Result<()> {
    let cluster =
        gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors(kind, sources, scales)?;
    gxtb_get_kfock_hadamard_cluster_add(target, basis, &cluster)
}

/// Apply all recovered `get_kfock` Hadamard clusters from descriptor-complete sources.
///
/// This is the non-lossy production boundary for the decompiled finite
/// `get_kfock` call groups.  It keeps `iStack_bc0`, `iStack_b60`, `iStack_b00`,
/// `iStack_aa0`, `iStack_a40`, and `iStack_9e0` as independent source windows.
/// The older alias entry points below remain as compatibility wrappers for
/// tests that intentionally reproduce the reviewed-but-lossy collapsed model.
pub fn gxtb_get_kfock_hadamard_clusters_add_from_recovered_descriptor_sources_with_cluster_scales<
    'a,
>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    sources: &GxtbKfockHadamardDescriptorSources<'a>,
    scales: &GxtbKfockHadamardClusterScaleSet<'a>,
) -> Result<()> {
    let clusters = [
        GxtbKfockHadamardClusterKind::Cluster1,
        GxtbKfockHadamardClusterKind::Cluster2,
        GxtbKfockHadamardClusterKind::Cluster3,
    ]
    .into_iter()
    .map(|kind| {
        gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors(kind, sources, scales.get(kind))
    })
    .collect::<Result<Vec<_>>>()?;

    for cluster in clusters {
        gxtb_get_kfock_hadamard_cluster_add(target, basis, &cluster)?;
    }
    Ok(())
}

/// Apply all recovered `get_kfock` Hadamard clusters from descriptor-complete sources
/// while sharing one scale set across clusters.
pub fn gxtb_get_kfock_hadamard_clusters_add_from_recovered_descriptor_sources<'a>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    sources: &GxtbKfockHadamardDescriptorSources<'a>,
    scales: &GxtbKfockHadamardScaleInputs<'a>,
) -> Result<()> {
    let scale_set = GxtbKfockHadamardClusterScaleSet::from_shared(scales);
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_descriptor_sources_with_cluster_scales(
        target, basis, sources, &scale_set,
    )
}

/// Apply the three recovered finite `get_kfock` Hadamard clusters in x64 order.
///
/// This composes the reviewed descriptor-alias groups with the per-cluster
/// helper contracts: cluster 1 consumes explicit `var_760`, cluster 2 consumes
/// the current `iStack_d0` slice through `iStack_bc0/iStack_b60/iStack_b00`,
/// and cluster 3 consumes the current `var_4a8` slice through
/// `iStack_aa0/iStack_a40/iStack_9e0`. The default SCF exchange object still
/// keeps this recovered branch under
/// [`GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE`]; this helper
/// only removes caller-side orchestration from the decompile-backed path.
pub fn gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases<'a>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    inputs: GxtbKfockHadamardAliasInputs<'a>,
    scales: &GxtbKfockHadamardScaleInputs<'a>,
) -> Result<()> {
    let scale_set = GxtbKfockHadamardClusterScaleSet::from_shared(scales);
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_cluster_scales(
        target, basis, inputs, &scale_set,
    )
}

/// Apply recovered finite `get_kfock` Hadamard clusters with distinct scale sources.
///
/// This is the preferred decompile-backed entry point for the cluster sequence:
/// it preserves both descriptor aliasing and the x64 evidence that each cluster
/// can read scale/tensor state from a different hidden object base. Runtime
/// chemistry remains gated by
/// [`GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE`] until the
/// upstream source producers are wired into the SCC exchange object.
pub fn gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_cluster_scales<'a>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    inputs: GxtbKfockHadamardAliasInputs<'a>,
    scales: &GxtbKfockHadamardClusterScaleSet<'a>,
) -> Result<()> {
    let sources = gxtb_get_kfock_hadamard_descriptor_sources_from_recovered_aliases(inputs);
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_descriptor_sources_with_cluster_scales(
        target, basis, &sources, scales,
    )
}

/// Apply recovered Hadamard clusters after checking scale/tensor source labels.
///
/// This helper is meant for the next binary-wiring layer: it accepts the same
/// numerical scale views as the unlabeled cluster-scale path, but first checks
/// that the caller's source labels match the reviewed x64 object expressions.
/// Validation happens before descriptor assembly, so label mismatches cannot
/// leave partially written AO exchange output.
pub fn gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_labeled_cluster_scales<
    'a,
>(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    inputs: GxtbKfockHadamardAliasInputs<'a>,
    scales: &GxtbKfockHadamardClusterScaleSet<'a>,
    labels: &GxtbKfockHadamardClusterScaleSourceLabelSet,
) -> Result<()> {
    for kind in [
        GxtbKfockHadamardClusterKind::Cluster1,
        GxtbKfockHadamardClusterKind::Cluster2,
        GxtbKfockHadamardClusterKind::Cluster3,
    ] {
        gxtb_validate_kfock_hadamard_scale_source_labels(kind, labels.get(kind))?;
    }
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_cluster_scales(
        target, basis, inputs, scales,
    )
}

/// Apply one recovered `get_kfock` Hadamard cluster through safe Rust helpers.
///
/// This is a decompile-backed orchestration boundary, not the full `get_kfock`
/// implementation. It preserves the recovered helper set and order while the
/// caller supplies explicit source matrices, scale descriptors, and prefactors.
pub fn gxtb_get_kfock_hadamard_cluster_add(
    target: &mut Array2<Real>,
    basis: &BasisSet,
    cluster: &GxtbKfockHadamardCluster<'_>,
) -> Result<()> {
    validate_gxtb_get_kfock_hadamard_cluster(cluster)?;
    for &helper in cluster.kind.helper_order() {
        match helper {
            GxtbKfockHadamardOp::Shell => {
                let term = cluster.shell.as_ref().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB get_kfock {:?} is missing shell_hadamard_add input",
                        cluster.kind
                    ))
                })?;
                gxtb_shell_hadamard_add(
                    target,
                    term.source.view(),
                    basis,
                    term.scale.view(),
                    term.prefactor,
                )?;
            }
            GxtbKfockHadamardOp::Atom => {
                let term = cluster.atom.as_ref().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB get_kfock {:?} is missing atom_hadamard_add input",
                        cluster.kind
                    ))
                })?;
                gxtb_atom_hadamard_add(
                    target,
                    term.source.view(),
                    basis,
                    term.scale.view(),
                    term.prefactor,
                )?;
            }
            GxtbKfockHadamardOp::OnsiteFx => {
                let term = cluster.onsite_fx.as_ref().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB get_kfock {:?} is missing onsite_fx_hadamard_add input",
                        cluster.kind
                    ))
                })?;
                gxtb_onsite_fx_tensor_hadamard_add(
                    target,
                    term.source.view(),
                    basis,
                    term.tensor.view(),
                    term.prefactor,
                )?;
            }
            GxtbKfockHadamardOp::OnsiteRi => {
                let term = cluster.onsite_ri.as_ref().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB get_kfock {:?} is missing onsite_ri_hadamard_add input",
                        cluster.kind
                    ))
                })?;
                gxtb_onsite_ri_tensor_hadamard_add(
                    target,
                    term.source.view(),
                    basis,
                    term.tensor.view(),
                    term.prefactor,
                )?;
            }
        }
    }
    Ok(())
}

fn validate_gxtb_get_kfock_hadamard_cluster(cluster: &GxtbKfockHadamardCluster<'_>) -> Result<()> {
    for (helper, present) in [
        (GxtbKfockHadamardOp::Shell, cluster.shell.is_some()),
        (GxtbKfockHadamardOp::Atom, cluster.atom.is_some()),
        (GxtbKfockHadamardOp::OnsiteFx, cluster.onsite_fx.is_some()),
        (GxtbKfockHadamardOp::OnsiteRi, cluster.onsite_ri.is_some()),
    ] {
        if present && !cluster.kind.has_helper(helper) {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock {:?} does not contain recovered helper {:?}",
                cluster.kind, helper
            )));
        }
    }
    Ok(())
}

/// Add the decompiled shell-pair Hadamard AO-block contribution.
///
/// The x64 `shell_hadamard_add` worker uses the same core FMA shape as the
/// onsite-RI helper family: skip tiny scalars and add a scaled source AO block
/// into the target. The caller owns the chemistry-specific scalar source; this
/// helper only ports the directed shell-pair AO block operation.
pub fn gxtb_shell_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    shell_pair_scale: ArrayView2<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB shell Hadamard prefactor must be finite, got {prefactor}"
        )));
    }
    validate_ofx_matrix_inputs(basis, "g-xTB shell Hadamard add", target.view(), source)?;
    if shell_pair_scale.dim() != (basis.nsh, basis.nsh) {
        return Err(Error::InvalidInput(format!(
            "g-xTB shell Hadamard scale must have shape ({}, {}), got {:?}",
            basis.nsh,
            basis.nsh,
            shell_pair_scale.dim()
        )));
    }

    for col_shell in 0..basis.nsh {
        let col_start = basis.iao_sh[col_shell];
        let col_end = col_start + basis.nao_sh[col_shell];
        for row_shell in 0..basis.nsh {
            let scale = shell_pair_scale[[row_shell, col_shell]];
            if !scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB shell Hadamard scale ({row_shell},{col_shell}) must be finite, got {scale}"
                )));
            }
            let effective_scale = prefactor * scale;
            if !effective_scale.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB shell Hadamard effective scale ({row_shell},{col_shell}) is invalid: {effective_scale}"
                )));
            }
            if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                continue;
            }

            let row_start = basis.iao_sh[row_shell];
            let row_end = row_start + basis.nao_sh[row_shell];
            for mu in row_start..row_end {
                for nu in col_start..col_end {
                    target[[mu, nu]] += effective_scale * source[[mu, nu]];
                }
            }
        }
    }

    Ok(())
}

/// Add the decompiled atom-pair Hadamard AO-block contribution.
///
/// This is the atom-granular counterpart to `gxtb_shell_hadamard_add`. The
/// recovered `atom_hadamard_add` worker consumes one scalar per directed atom
/// pair and applies it to every AO block whose row shell belongs to the row
/// atom and whose column shell belongs to the column atom.
pub fn gxtb_atom_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    atom_pair_scale: ArrayView2<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB atom Hadamard prefactor must be finite, got {prefactor}"
        )));
    }
    validate_ofx_matrix_inputs(basis, "g-xTB atom Hadamard add", target.view(), source)?;
    let nat = basis.nsh_at.len();
    if atom_pair_scale.dim() != (nat, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB atom Hadamard scale must have shape ({nat}, {nat}), got {:?}",
            atom_pair_scale.dim()
        )));
    }

    for col_atom in 0..nat {
        for row_atom in 0..nat {
            let scale = atom_pair_scale[[row_atom, col_atom]];
            if !scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB atom Hadamard scale ({row_atom},{col_atom}) must be finite, got {scale}"
                )));
            }
            let effective_scale = prefactor * scale;
            if !effective_scale.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB atom Hadamard effective scale ({row_atom},{col_atom}) is invalid: {effective_scale}"
                )));
            }
            if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                continue;
            }

            for local_col in 0..basis.nsh_at[col_atom] {
                let col_shell = basis.ish_at[col_atom] + local_col;
                let col_start = basis.iao_sh[col_shell];
                let col_end = col_start + basis.nao_sh[col_shell];
                for local_row in 0..basis.nsh_at[row_atom] {
                    let row_shell = basis.ish_at[row_atom] + local_row;
                    let row_start = basis.iao_sh[row_shell];
                    let row_end = row_start + basis.nao_sh[row_shell];
                    for mu in row_start..row_end {
                        for nu in col_start..col_end {
                            target[[mu, nu]] += effective_scale * source[[mu, nu]];
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Add the decompiled onsite-RI Hadamard AO block contribution.
///
/// The x64 `onsite_ri_hadamard_add` wrapper dispatches to `fcn.08028410`, whose
/// inner loop loads a scalar, skips it when `abs(scalar) < epsilon(1.0)`, and
/// performs `target_block += scalar * source_block` over each same-shell AO
/// block. This helper keeps the chemistry-specific scalar source explicit for
/// now: `shell_scale[ish] * prefactor` is the scalar consumed by that loop.
pub fn gxtb_onsite_ri_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    shell_scale: &[Real],
    prefactor: Real,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-RI Hadamard prefactor must be finite, got {prefactor}"
        )));
    }
    if shell_scale.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-RI Hadamard needs {} shell scales, got {}",
            basis.nsh,
            shell_scale.len()
        )));
    }
    validate_ofx_matrix_inputs(basis, "g-xTB onsite-RI Hadamard add", target.view(), source)?;

    for (ish, &scale) in shell_scale.iter().enumerate() {
        if !scale.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-RI Hadamard shell scale {ish} must be finite, got {scale}"
            )));
        }
        let effective_scale = prefactor * scale;
        if !effective_scale.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB onsite-RI Hadamard effective shell scale {ish} is invalid: {effective_scale}"
            )));
        }
        if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
            continue;
        }

        let ao_start = basis.iao_sh[ish];
        let ao_end = ao_start + basis.nao_sh[ish];
        for mu in ao_start..ao_end {
            for nu in ao_start..ao_end {
                target[[mu, nu]] += effective_scale * source[[mu, nu]];
            }
        }
    }

    Ok(())
}

/// Add the decompiled onsite-FX rank-4 tensor Hadamard AO-block contribution.
///
/// `new_exchange_fock` builds slot `0x178`/descriptor offset `0x1a0` as a
/// rank-4 tensor. The recovered `onsite_fx_hadamard_add` worker multiplies each
/// selected scalar by a caller prefactor, skips values below `epsilon(1.0)`,
/// and applies `target[B_shell AO block, A_shell AO block] += scalar *
/// source[...]`. The scalar source stays explicit until the full `get_kfock`
/// source-field wiring is recovered.
pub fn gxtb_onsite_fx_tensor_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    gxtb_rank4_atom_shell_hadamard_add(
        target,
        source,
        basis,
        tensor,
        prefactor,
        "g-xTB onsite-FX tensor Hadamard add slot 0x178",
    )
}

/// Add the decompiled onsite-FX tensor symmetric-vector shell contraction.
///
/// The x64 `onsite_fx_symv` worker `fcn.08026608` first reduces the source AO
/// vector over each active source shell on an atom. If the shell sum is above
/// the recovered `epsilon(1.0)` threshold, it adds
/// `tensor[local_target, local_source, atom, atom] * shell_sum` to every AO in
/// each same-atom target shell. This is the vector primitive used by
/// `get_kfock` before the later Hadamard block additions.
pub fn gxtb_onsite_fx_tensor_symv(
    target: &mut [Real],
    source: &[Real],
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<()> {
    if target.len() != basis.nao || source.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX symv needs source/target vectors with {} AOs, got target={} source={}",
            basis.nao,
            target.len(),
            source.len()
        )));
    }
    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, "onsite-FX symv")?;
    if tensor.dim() != (max_shells, max_shells, nat, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX symv tensor must have shape ({max_shells}, {max_shells}, {nat}, {nat}), got {:?}",
            tensor.dim()
        )));
    }
    for (ao, &value) in source.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-FX symv source AO {ao} must be finite, got {value}"
            )));
        }
    }
    for (ao, &value) in target.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-FX symv target AO {ao} must start finite, got {value}"
            )));
        }
    }

    for atom in 0..nat {
        for local_source in 0..basis.nsh_at[atom] {
            let source_shell = basis.ish_at[atom] + local_source;
            let source_start = basis.iao_sh[source_shell];
            let source_end = source_start + basis.nao_sh[source_shell];
            let shell_sum = source[source_start..source_end].iter().sum::<Real>();
            if !shell_sum.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB onsite-FX symv source shell {source_shell} sum is invalid: {shell_sum}"
                )));
            }
            if shell_sum.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                continue;
            }

            for local_target in 0..basis.nsh_at[atom] {
                let scale = tensor[[local_target, local_source, atom, atom]];
                if !scale.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB onsite-FX symv tensor scale ({local_target}, {local_source}, {atom}, {atom}) must be finite, got {scale}"
                    )));
                }
                let contribution = scale * shell_sum;
                if !contribution.is_finite() {
                    return Err(Error::Numerical(format!(
                        "g-xTB onsite-FX symv contribution ({local_target}, {local_source}, {atom}) is invalid: {contribution}"
                    )));
                }
                let target_shell = basis.ish_at[atom] + local_target;
                let target_start = basis.iao_sh[target_shell];
                let target_end = target_start + basis.nao_sh[target_shell];
                for value in &mut target[target_start..target_end] {
                    *value += contribution;
                }
            }
        }
    }

    Ok(())
}

/// Add the decompiled onsite-RI rank-4 tensor Hadamard AO-block contribution.
///
/// `new_exchange_fock` builds slot `0x288` with layout
/// `(local_shell_B, local_shell_A, atom_B, atom_A)`. The recovered
/// `onsite_ri_hadamard_add` worker then multiplies each scalar by a caller
/// prefactor, skips values below `epsilon(1.0)`, and applies
/// `target[B_shell AO block, A_shell AO block] += scalar * source[...]`.
pub fn gxtb_onsite_ri_tensor_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    gxtb_rank4_atom_shell_hadamard_add(
        target,
        source,
        basis,
        tensor,
        prefactor,
        "g-xTB onsite-RI tensor Hadamard add slot 0x288",
    )
}

fn gxtb_rank4_atom_shell_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
    prefactor: Real,
    label: &str,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "{label} prefactor must be finite, got {prefactor}"
        )));
    }
    validate_ofx_matrix_inputs(basis, label, target.view(), source)?;
    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, label)?;
    if tensor.dim() != (max_shells, max_shells, nat, nat) {
        return Err(Error::InvalidInput(format!(
            "{label} must have shape ({max_shells}, {max_shells}, {nat}, {nat}), got {:?}",
            tensor.dim()
        )));
    }

    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            let shell_a = basis.ish_at[atom_a] + local_a;
            let col_start = basis.iao_sh[shell_a];
            let col_end = col_start + basis.nao_sh[shell_a];
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    let scale = tensor[[local_b, local_a, atom_b, atom_a]];
                    if !scale.is_finite() {
                        return Err(Error::InvalidInput(format!(
                            "{label} scale ({local_b}, {local_a}, {atom_b}, {atom_a}) must be finite, got {scale}"
                        )));
                    }
                    let effective_scale = prefactor * scale;
                    if !effective_scale.is_finite() {
                        return Err(Error::Numerical(format!(
                            "{label} effective scale ({local_b}, {local_a}, {atom_b}, {atom_a}) is invalid: {effective_scale}"
                        )));
                    }
                    if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                        continue;
                    }

                    let shell_b = basis.ish_at[atom_b] + local_b;
                    let row_start = basis.iao_sh[shell_b];
                    let row_end = row_start + basis.nao_sh[shell_b];
                    for mu in row_start..row_end {
                        for nu in col_start..col_end {
                            target[[mu, nu]] += effective_scale * source[[mu, nu]];
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Evaluate the g-xTB OFX onsite energy from SI Eq. 155.
///
/// `dual_density` is `P_tilde` from SI Eq. 156. `lambda` is the AO-resolved
/// onsite exchange integral matrix
/// `Lambda_A,kappa,lambda = alpha * (kappa lambda | f_FX | kappa lambda)`;
/// callers are expected to provide values only for atom-local AO pairs. This
/// helper deliberately keeps integral generation separate from the energy
/// assembly, because the binary `get_kfock` path stores the one-center
/// integrals in constructor-owned data recovered separately from the paper
/// expression.
pub fn ofx_energy_from_dual_density(
    basis: &BasisSet,
    dual_density: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
) -> Result<Real> {
    validate_ofx_matrix_inputs(basis, "OFX energy", dual_density, lambda)?;

    let mut energy = 0.0;
    for kappa in 0..basis.nao {
        for lambda_ao in 0..basis.nao {
            if kappa == lambda_ao || basis.ao2at[kappa] != basis.ao2at[lambda_ao] {
                continue;
            }
            energy += dual_density[[kappa, lambda_ao]]
                * lambda[[kappa, lambda_ao]]
                * dual_density[[kappa, lambda_ao]];
        }
    }

    for iat in 0..basis.nsh_at.len() {
        let shell_start = basis.ish_at[iat];
        let shell_end = shell_start + basis.nsh_at[iat];
        for ish in shell_start..shell_end {
            let angular = shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
            if angular == 0 {
                continue;
            }
            let ao_start = basis.iao_sh[ish];
            let ao_end = ao_start + basis.nao_sh[ish];
            let degeneracy = (2 * angular + 1) as Real;
            for kappa in ao_start..ao_end {
                for lambda_ao in ao_start..ao_end {
                    let delta = if kappa == lambda_ao { 1.0 } else { 0.0 };
                    let factor = (degeneracy * delta - 1.0) / degeneracy;
                    energy += factor
                        * dual_density[[kappa, kappa]]
                        * lambda[[kappa, lambda_ao]]
                        * dual_density[[lambda_ao, lambda_ao]];
                }
            }
        }
    }

    Ok(energy)
}

/// One-center exchange integral `Lambda0` from the recovered x64 table.
///
/// g-xTB SI Sec. 1.16 defines `Lambda_A,kappa,lambda =
/// alpha * (kappa lambda | f_FX | kappa lambda)`. The unscaled integral table
/// comes from the closed `tblite_data_onecxints::onecxints` object; the
/// accompanying `lidx` map selects one of ten shell-pair channels for angular
/// momenta `s,p,d,f`.
pub fn gxtb_onecenter_exchange_integral(
    atomic_number: usize,
    lhs_angular: usize,
    rhs_angular: usize,
) -> Option<Real> {
    if atomic_number == 0
        || atomic_number > gxtb_onecxints_data::MAX_ELEM
        || lhs_angular >= gxtb_onecxints_data::MAX_ANGULAR
        || rhs_angular >= gxtb_onecxints_data::MAX_ANGULAR
    {
        return None;
    }
    let (lower, upper) = if lhs_angular <= rhs_angular {
        (lhs_angular, rhs_angular)
    } else {
        (rhs_angular, lhs_angular)
    };
    let channel = gxtb_onecxints_data::LIDX[lower + gxtb_onecxints_data::MAX_ANGULAR * upper];
    gxtb_onecxints_data::ONECENTER_EXCHANGE_INTEGRALS
        .get(atomic_number - 1)
        .and_then(|row| row.get(channel))
        .copied()
}

/// Build `new_exchange_fock` one-center exchange tensor slot `0x208`.
///
/// The x86_64 `add_exchange` path calls `get_onecenter_exchange_ints` before
/// `new_exchange_fock`; the constructor then copies that rank-3 descriptor into
/// object slot `0x208`. The recovered descriptor layout is
/// `(local inner shell, local outer shell, atom)`, and the values are the raw
/// unscaled one-center exchange integrals `Lambda0[Z,l_inner,l_outer]`. The
/// later AO `Lambda` builder applies the SI Eq. 155 Fock-exchange fraction
/// separately.
pub fn gxtb_fock_onecenter_exchange_tensor_from_tables(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<Array3<Real>> {
    let (max_shells, nat) = validate_gxtb_fock_onecenter_tensor_inputs(structure, basis)?;

    let mut shell_angular = Vec::with_capacity(basis.nsh);
    for ish in 0..basis.nsh {
        shell_angular.push(shell_angular_from_ao_count(basis.nao_sh[ish], ish)?);
    }

    let mut tensor = Array3::zeros((max_shells, max_shells, nat));
    for atom in 0..nat {
        let z = structure.elements[atom].atomic_number() as usize;
        let shell_start = basis.ish_at[atom];
        for local_outer in 0..basis.nsh_at[atom] {
            let outer_shell = shell_start + local_outer;
            let outer_l = shell_angular[outer_shell];
            for local_inner in 0..basis.nsh_at[atom] {
                let inner_shell = shell_start + local_inner;
                let inner_l = shell_angular[inner_shell];
                let value = gxtb_onecenter_exchange_integral(z, inner_l, outer_l).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB one-center exchange slot 0x208 table does not cover atom {atom} with Z={z}, l_inner={inner_l}, l_outer={outer_l}"
                    ))
                })?;
                tensor[[local_inner, local_outer, atom]] = value;
            }
        }
    }

    Ok(tensor)
}

/// Build the AO-resolved OFX `Lambda` matrix from the recovered one-center table.
///
/// The returned matrix is already scaled by the base Fock-exchange fraction
/// `alpha`, matching SI Eq. 155. Values are filled only for AO pairs on the
/// same atom; off-atom entries remain zero.
pub fn gxtb_ofx_lambda_from_onecenter_table(
    structure: &Structure,
    basis: &BasisSet,
    fock_exchange_fraction: Real,
) -> Result<Array2<Real>> {
    validate_gxtb_ofx_lambda_inputs(structure, basis, fock_exchange_fraction)?;

    let mut shell_angular = Vec::with_capacity(basis.nsh);
    for ish in 0..basis.nsh {
        shell_angular.push(shell_angular_from_ao_count(basis.nao_sh[ish], ish)?);
    }

    let mut lambda = Array2::zeros((basis.nao, basis.nao));
    for mu in 0..basis.nao {
        let atom_mu = basis.ao2at[mu];
        let shell_mu = basis.ao2sh[mu];
        let z = structure.elements[atom_mu].atomic_number() as usize;
        for nu in 0..basis.nao {
            if basis.ao2at[nu] != atom_mu {
                continue;
            }
            let shell_nu = basis.ao2sh[nu];
            let value = gxtb_onecenter_exchange_integral(
                z,
                shell_angular[shell_mu],
                shell_angular[shell_nu],
            )
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB OFX one-center exchange table does not cover Z={z}, l={} and l={}",
                    shell_angular[shell_mu], shell_angular[shell_nu]
                ))
            })?;
            lambda[[mu, nu]] = fock_exchange_fraction * value;
        }
    }

    Ok(lambda)
}

/// Build the g-xTB OFX Fock matrix from SI Eq. 159.
///
/// `dual_density` is `P_tilde` from SI Eq. 156, and `lambda` is the
/// AO-resolved onsite exchange integral matrix from SI Eq. 155. This routine
/// assembles only the paper-level OFX contribution; construction of the
/// one-center exchange-integral `Lambda` matrix remains a separate
/// decompile/source-backed step.
pub fn ofx_fock_from_dual_density(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    dual_density: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    validate_ofx_matrix_inputs(basis, "OFX Fock", dual_density, lambda)?;
    let shape = (basis.nao, basis.nao);
    if overlap.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "OFX Fock needs overlap matrix with shape {:?}, got {:?}",
            shape,
            overlap.dim()
        )));
    }

    let mut fock = Array2::zeros(shape);
    for mu in 0..basis.nao {
        for nu in 0..basis.nao {
            let mut value = 0.0;

            for lambda_ao in 0..basis.nao {
                if lambda_ao == mu || basis.ao2at[lambda_ao] != basis.ao2at[mu] {
                    continue;
                }
                value += 0.5
                    * (overlap[[nu, lambda_ao]]
                        * lambda[[mu, lambda_ao]]
                        * dual_density[[mu, lambda_ao]]
                        + dual_density[[mu, lambda_ao]]
                            * lambda[[mu, lambda_ao]]
                            * overlap[[nu, lambda_ao]]);
            }

            for kappa in 0..basis.nao {
                if kappa == nu || basis.ao2at[kappa] != basis.ao2at[nu] {
                    continue;
                }
                value += 0.5
                    * (overlap[[kappa, mu]] * lambda[[kappa, nu]] * dual_density[[kappa, nu]]
                        + dual_density[[kappa, nu]] * lambda[[kappa, nu]] * overlap[[kappa, mu]]);
            }

            for iat in 0..basis.nsh_at.len() {
                let shell_start = basis.ish_at[iat];
                let shell_end = shell_start + basis.nsh_at[iat];
                for ish in shell_start..shell_end {
                    let angular = shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
                    if angular == 0 {
                        continue;
                    }
                    let ao_start = basis.iao_sh[ish];
                    let ao_end = ao_start + basis.nao_sh[ish];
                    if (ao_start..ao_end).contains(&mu) {
                        for lambda_ao in ao_start..ao_end {
                            value += 0.25
                                * overlap[[nu, mu]]
                                * ofx_rotational_factor(angular, mu, lambda_ao)
                                * lambda[[mu, lambda_ao]]
                                * dual_density[[lambda_ao, lambda_ao]];
                        }
                        for kappa in ao_start..ao_end {
                            value += 0.25
                                * dual_density[[kappa, kappa]]
                                * ofx_rotational_factor(angular, kappa, mu)
                                * lambda[[kappa, mu]]
                                * overlap[[nu, mu]];
                        }
                    }
                    if (ao_start..ao_end).contains(&nu) {
                        for lambda_ao in ao_start..ao_end {
                            value += 0.25
                                * overlap[[nu, mu]]
                                * ofx_rotational_factor(angular, nu, lambda_ao)
                                * lambda[[nu, lambda_ao]]
                                * dual_density[[lambda_ao, lambda_ao]];
                        }
                        for kappa in ao_start..ao_end {
                            value += 0.25
                                * dual_density[[kappa, kappa]]
                                * ofx_rotational_factor(angular, kappa, nu)
                                * lambda[[kappa, nu]]
                                * overlap[[nu, mu]];
                        }
                    }
                }
            }

            fock[[mu, nu]] = value;
        }
    }

    Ok(fock)
}

/// AO-space onsite Fock-exchange correction for the SCF dense-Fock hook.
///
/// This is the production boundary for SI Eqs. 155, 156, and 159. `Lambda`
/// comes from the recovered one-center exchange table and is already scaled by
/// the g-xTB Fock-exchange fraction `alpha`. The separate onsite-RI/BO branch
/// visible in decompiled `get_kfock` is not part of this object.
#[derive(Debug, Clone)]
pub struct GxtbOfxDenseFock {
    lambda: Array2<Real>,
}

impl GxtbOfxDenseFock {
    pub fn from_lambda(lambda: Array2<Real>) -> Result<Self> {
        if lambda.nrows() == 0 || lambda.nrows() != lambda.ncols() {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda must be non-empty and square, got {:?}",
                lambda.dim()
            )));
        }
        Ok(Self { lambda })
    }

    /// Build dense onsite Fock exchange from the recovered one-center table.
    pub fn from_gxtb_tables(
        structure: &Structure,
        basis: &BasisSet,
        fock_exchange_fraction: Real,
    ) -> Result<Self> {
        let lambda =
            gxtb_ofx_lambda_from_onecenter_table(structure, basis, fock_exchange_fraction)?;
        Self::from_lambda(lambda)
    }

    /// Build dense onsite Fock exchange with recovered g-xTB defaults.
    ///
    /// The x64 `add_exchange` constructor passes `alpha = 0.15`; the same
    /// scalar scales the SI Eq. 155 one-center `Lambda` table.
    pub fn from_gxtb_tables_with_gxtb_defaults(
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Self> {
        Self::from_gxtb_tables(structure, basis, GXTB_MFX_FOCK_EXCHANGE_FRACTION)
    }

    pub fn lambda(&self) -> ArrayView2<'_, Real> {
        self.lambda.view()
    }

    fn validate_input(&self, input: DenseFockInput<'_>, fock_len: Option<usize>) -> Result<()> {
        let nao = self.lambda.nrows();
        if input.basis.nao() != nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda has {nao} AOs but basis has {}",
                input.basis.nao()
            )));
        }
        if input.structure.natoms != input.basis.nsh_at.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX structure/basis atom count mismatch: {} atoms, {} basis atom shell counts",
                input.structure.natoms,
                input.basis.nsh_at.len()
            )));
        }
        if input.overlap.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX overlap shape {:?} does not match Lambda shape {:?}",
                input.overlap.dim(),
                self.lambda.dim()
            )));
        }
        if input.nspin > input.density.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX input requests {} spin channels but only {} density matrices are available",
                input.nspin,
                input.density.len()
            )));
        }
        if let Some(fock_len) = fock_len {
            if input.nspin > fock_len {
                return Err(Error::InvalidInput(format!(
                    "g-xTB OFX input requests {} spin channels but only {fock_len} Fock matrices are available",
                    input.nspin
                )));
            }
        }
        for spin in 0..input.nspin {
            if input.density[spin].dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "g-xTB OFX density channel {spin} shape {:?} does not match Lambda shape {:?}",
                    input.density[spin].dim(),
                    self.lambda.dim()
                )));
            }
        }
        Ok(())
    }
}

impl DenseFockContribution for GxtbOfxDenseFock {
    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        self.validate_input(input, Some(fock.len()))?;
        for spin in 0..input.nspin {
            if fock[spin].dim() != self.lambda.dim() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB OFX Fock channel {spin} shape {:?} does not match Lambda shape {:?}",
                    fock[spin].dim(),
                    self.lambda.dim()
                )));
            }
            let dual_density = ofx_dual_density(input.overlap.view(), input.density[spin].view())?;
            let delta = ofx_fock_from_dual_density(
                input.basis,
                input.overlap.view(),
                dual_density.view(),
                self.lambda.view(),
            )?;
            fock[spin] += &delta;
        }
        Ok(())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        self.validate_input(input, None)?;
        let mut energy = 0.0;
        for spin in 0..input.nspin {
            let dual_density = ofx_dual_density(input.overlap.view(), input.density[spin].view())?;
            energy +=
                ofx_energy_from_dual_density(input.basis, dual_density.view(), self.lambda.view())?;
        }
        Ok(energy)
    }
}

/// AO-gamma backed dense MFX contribution for the SCF dense-Fock hook.
///
/// This is the production boundary for SI Eqs. 151-153. The table-backed
/// constructor builds the AO-expanded `gamma^MFX` matrix with SI Eq. 149; the
/// remaining exchange work is to recover the binary constructor defaults,
/// default `R0_AB` source, and onsite exchange correction.
#[derive(Debug, Clone)]
pub struct GxtbMfxDenseFock {
    gamma: Array2<Real>,
}

impl GxtbMfxDenseFock {
    pub fn from_ao_gamma(gamma: Array2<Real>) -> Result<Self> {
        if gamma.nrows() == 0 || gamma.nrows() != gamma.ncols() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX AO gamma must be non-empty and square, got {:?}",
                gamma.dim()
            )));
        }
        Ok(Self { gamma })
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
        parameters: GxtbMfxKernelParameters,
    ) -> Result<Self> {
        let gamma =
            gxtb_mfx_ao_gamma_from_tables(structure, basis, reference_distances, parameters)?;
        Self::from_ao_gamma(gamma)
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
            GxtbMfxKernelParameters::gxtb_2025_defaults(),
        )
    }

    pub fn gamma(&self) -> ArrayView2<'_, Real> {
        self.gamma.view()
    }

    fn validate_input(&self, input: DenseFockInput<'_>, fock_len: Option<usize>) -> Result<()> {
        let nao = self.gamma.nrows();
        if input.basis.nao() != nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX gamma has {nao} AOs but basis has {}",
                input.basis.nao()
            )));
        }
        if input.structure.natoms != input.basis.nsh_at.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX structure/basis atom count mismatch: {} atoms, {} basis atom shell counts",
                input.structure.natoms,
                input.basis.nsh_at.len()
            )));
        }
        if input.overlap.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX overlap shape {:?} does not match AO gamma shape {:?}",
                input.overlap.dim(),
                self.gamma.dim()
            )));
        }
        if input.nspin > input.density.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX input requests {} spin channels but only {} density matrices are available",
                input.nspin,
                input.density.len()
            )));
        }
        if let Some(fock_len) = fock_len {
            if input.nspin > fock_len {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX input requests {} spin channels but only {fock_len} Fock matrices are available",
                    input.nspin
                )));
            }
        }
        for spin in 0..input.nspin {
            if input.density[spin].dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX density channel {spin} shape {:?} does not match AO gamma shape {:?}",
                    input.density[spin].dim(),
                    self.gamma.dim()
                )));
            }
        }
        Ok(())
    }
}

impl DenseFockContribution for GxtbMfxDenseFock {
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
/// MFX and OFX are paper-defined SI Secs. 1.15-1.16 terms. The
/// `recovered_kfock_hadamard` slot names the decompile-backed helper clusters
/// at the same exchange-Fock boundary and keeps them explicitly zero-scaled in
/// default production until their source producers are wired.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbExchangeTermWeights {
    pub mfx: Real,
    pub ofx: Real,
    pub recovered_kfock_hadamard: Real,
}

/// Runtime-visible exchange term that is implemented or recovered but disabled.
///
/// This is intentionally small metadata, not a replacement for tests. It keeps
/// paper/SI or decompile-backed terms visible at the SCF wiring point when the
/// released binary path has not enabled the contribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbInactiveExchangeTerm {
    pub name: &'static str,
    pub scale: Real,
    pub reason: &'static str,
}

const GXTB_INACTIVE_EXCHANGE_TERMS: [GxtbInactiveExchangeTerm; 1] = [GxtbInactiveExchangeTerm {
    name: "recovered get_kfock Hadamard clusters",
    scale: GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE,
    reason: "the x64 helper clusters are ported, but the source-producer alias chain for onsite-RI/BO fields is not fully recovered",
}];

impl GxtbExchangeTermWeights {
    /// Default finite-runtime weights for SI Secs. 1.15-1.16 exchange.
    ///
    /// MFX and OFX are active because their paper equations and source tables
    /// are wired. The recovered `get_kfock` Hadamard clusters remain multiplied
    /// by `0.0` until the source-field alias chain is fully recovered.
    pub fn binary_parity_defaults() -> Self {
        Self {
            mfx: 1.0,
            ofx: 1.0,
            recovered_kfock_hadamard: GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE,
        }
    }

    fn validate(self) -> Result<()> {
        for (name, value) in [
            ("MFX", self.mfx),
            ("OFX", self.ofx),
            (
                "recovered get_kfock Hadamard",
                self.recovered_kfock_hadamard,
            ),
        ] {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB exchange term weight {name} must be finite, got {value}"
                )));
            }
        }
        if self.recovered_kfock_hadamard != 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock Hadamard exchange cannot be enabled before source producers are wired; got scale {}",
                self.recovered_kfock_hadamard
            )));
        }
        Ok(())
    }
}

/// Combined dense exchange contribution for the verified g-xTB paper terms.
///
/// This object composes SI Sec. 1.15 MFX and SI Sec. 1.16 OFX as one
/// `DenseFockContribution`, matching the additive structure visible in the
/// decompiled `get_kfock` caller. It also carries an explicit zero-scaled slot
/// for the recovered but not-yet-wired `get_kfock` Hadamard branch so default
/// runtime exchange does not silently omit that implementation surface.
#[derive(Debug, Clone)]
pub struct GxtbMfxOfxDenseFock {
    mfx: GxtbMfxDenseFock,
    ofx: GxtbOfxDenseFock,
    term_weights: GxtbExchangeTermWeights,
}

impl GxtbMfxOfxDenseFock {
    pub fn new(mfx: GxtbMfxDenseFock, ofx: GxtbOfxDenseFock) -> Result<Self> {
        Self::with_term_weights(mfx, ofx, GxtbExchangeTermWeights::binary_parity_defaults())
    }

    pub fn with_term_weights(
        mfx: GxtbMfxDenseFock,
        ofx: GxtbOfxDenseFock,
        term_weights: GxtbExchangeTermWeights,
    ) -> Result<Self> {
        term_weights.validate()?;
        let mfx_nao = mfx.gamma().nrows();
        let ofx_nao = ofx.lambda().nrows();
        if mfx_nao != ofx_nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB combined MFX+OFX exchange needs matching AO dimensions, got MFX {mfx_nao} and OFX {ofx_nao}"
            )));
        }
        Ok(Self {
            mfx,
            ofx,
            term_weights,
        })
    }

    /// Build combined dense exchange from explicit MFX and OFX scalar inputs.
    pub fn from_gxtb_tables(
        structure: &Structure,
        basis: &BasisSet,
        reference_distances: ArrayView2<'_, Real>,
        parameters: GxtbMfxKernelParameters,
        fock_exchange_fraction: Real,
    ) -> Result<Self> {
        Self::new(
            GxtbMfxDenseFock::from_gxtb_tables(structure, basis, reference_distances, parameters)?,
            GxtbOfxDenseFock::from_gxtb_tables(structure, basis, fock_exchange_fraction)?,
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
        Self::new(
            GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?,
            GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?,
        )
    }

    pub fn mfx(&self) -> &GxtbMfxDenseFock {
        &self.mfx
    }

    pub fn ofx(&self) -> &GxtbOfxDenseFock {
        &self.ofx
    }

    pub fn term_weights(&self) -> GxtbExchangeTermWeights {
        self.term_weights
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
    ) -> Result<GxtbDenseExchangeEnergy> {
        let input = DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
        };
        let e_mfx = self.mfx.energy(input)?;
        let e_ofx = self.ofx.energy(input)?;
        let e_recovered =
            inactive_recovered_kfock_hadamard_energy(self.term_weights.recovered_kfock_hadamard)?;
        let total = self.term_weights.mfx * e_mfx
            + self.term_weights.ofx * e_ofx
            + self.term_weights.recovered_kfock_hadamard * e_recovered;
        Ok(GxtbDenseExchangeEnergy {
            mfx: e_mfx,
            ofx: e_ofx,
            recovered_kfock_hadamard: e_recovered,
            total,
        })
    }

    /// Exchange branches present in the implementation but zero-scaled by default.
    ///
    /// The recovered `get_kfock` Hadamard clusters are part of the binary Fock
    /// assembly surface, but their source-producer alias chain is not complete
    /// enough to enable without breaking parity. Keeping the term visible here
    /// makes the `0.0 * term` policy inspectable at runtime.
    pub fn inactive_exchange_terms(&self) -> &'static [GxtbInactiveExchangeTerm] {
        &GXTB_INACTIVE_EXCHANGE_TERMS
    }
}

impl DenseFockContribution for GxtbMfxOfxDenseFock {
    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        add_scaled_dense_fock_contribution(&mut self.mfx, input, fock, self.term_weights.mfx)?;
        add_scaled_dense_fock_contribution(&mut self.ofx, input, fock, self.term_weights.ofx)?;
        add_inactive_recovered_kfock_hadamard_contribution(
            self.term_weights.recovered_kfock_hadamard,
        )?;
        Ok(())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        let e_mfx = self.mfx.energy(input)?;
        let e_ofx = self.ofx.energy(input)?;
        let e_recovered =
            inactive_recovered_kfock_hadamard_energy(self.term_weights.recovered_kfock_hadamard)?;
        let total = self.term_weights.mfx * e_mfx
            + self.term_weights.ofx * e_ofx
            + self.term_weights.recovered_kfock_hadamard * e_recovered;
        if std::env::var_os(GXTB_EXCHANGE_TRACE_ENV).is_some() {
            eprintln!(
                "DBG_GXTB_EXCHANGE e_mfx={:.16e} e_ofx={:.16e} e_recovered_kfock_hadamard={:.16e} total={:.16e} weight_mfx={:.16e} weight_ofx={:.16e} weight_recovered={:.16e}",
                e_mfx,
                e_ofx,
                e_recovered,
                total,
                self.term_weights.mfx,
                self.term_weights.ofx,
                self.term_weights.recovered_kfock_hadamard
            );
        }
        Ok(total)
    }
}

fn add_inactive_recovered_kfock_hadamard_contribution(scale: Real) -> Result<()> {
    if scale == 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock Hadamard exchange cannot be enabled before source producers are wired; got scale {scale}"
        )))
    }
}

fn inactive_recovered_kfock_hadamard_energy(scale: Real) -> Result<Real> {
    add_inactive_recovered_kfock_hadamard_contribution(scale)?;
    Ok(0.0)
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

fn validate_square_same_shape(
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

fn validate_bocorr_pair_matrix(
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

fn validate_bocorr_atom_parameters(atom_parameters: &GxtbMfxAtomParameters) -> Result<()> {
    if atom_parameters.coefficient_scale.len() != atom_parameters.coefficient_radius.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO correction atom parameter length mismatch: {} scales and {} radii",
            atom_parameters.coefficient_scale.len(),
            atom_parameters.coefficient_radius.len()
        )));
    }

    for (iat, (&scale, &radius)) in atom_parameters
        .coefficient_scale
        .iter()
        .zip(&atom_parameters.coefficient_radius)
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

fn gxtb_fock_shell_scaling_by_atom_shell(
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

fn gxtb_fock_shell_hardness_and_average_exponents_by_atom_shell(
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

fn validate_gxtb_fock_atom_shell_descriptor(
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

fn validate_gxtb_fock_onecenter_tensor_inputs(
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

fn validate_gxtb_fock_atom_shell_basis(basis: &BasisSet, label: &str) -> Result<(usize, usize)> {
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

fn validate_nonnegative_fock_scale(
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

fn validate_positive_fock_hardness(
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

fn validate_fock_average_exponent(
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

fn hadamard(lhs: ArrayView2<'_, Real>, rhs: ArrayView2<'_, Real>) -> Array2<Real> {
    debug_assert_eq!(lhs.dim(), rhs.dim());
    Array2::from_shape_fn(lhs.dim(), |index| lhs[index] * rhs[index])
}

fn validate_ofx_matrix_inputs(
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

fn shell_angular_from_ao_count(ao_count: usize, shell: usize) -> Result<usize> {
    if ao_count == 0 || ao_count % 2 == 0 {
        return Err(Error::InvalidInput(format!(
            "OFX shell {shell} has invalid spherical AO count {ao_count}"
        )));
    }
    Ok((ao_count - 1) / 2)
}

fn ofx_rotational_factor(angular: usize, lhs_ao: usize, rhs_ao: usize) -> Real {
    let degeneracy = (2 * angular + 1) as Real;
    let delta = if lhs_ao == rhs_ao { 1.0 } else { 0.0 };
    (degeneracy * delta - 1.0) / degeneracy
}

fn validate_gxtb_ofx_lambda_inputs(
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

fn validate_gxtb_mfx_gamma_inputs(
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

fn atom_distance(structure: &Structure, iat: usize, jat: usize) -> Result<Real> {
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

fn mfx_pair_average_exponent(lhs: Real, rhs: Real) -> Result<Real> {
    if !lhs.is_finite() || !rhs.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX averaging exponents must be finite, got {lhs} and {rhs}"
        )));
    }
    Ok(lhs.max(rhs))
}

fn arithmetic_average(lhs: Real, rhs: Real) -> Real {
    0.5 * (lhs + rhs)
}

fn geometric_average(lhs: Real, rhs: Real) -> Real {
    (lhs * rhs).sqrt()
}

fn gxtb_mfx_rvdw_scale(atomic_number: usize) -> Result<Real> {
    let z0 = gxtb_mfx_param_element_index(atomic_number).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB MFX pa_rvdw_scale table does not cover atomic number {atomic_number}"
        ))
    })?;
    gxtb_param_data::REP_RVDW_SCALE
        .get(z0)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX pa_rvdw_scale table index {z0} is out of bounds"
            ))
        })
}

fn gxtb_mfx_vdw_pair_radius(zi: usize, zj: usize) -> Result<Real> {
    let index = gxtb_mfx_vdw_pair_table_index(zi, zj).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB MFX vdW pair radius is not tabulated for atomic numbers {zi} and {zj}"
        ))
    })?;
    gxtb_param_data::VDW_RAD_PAIR
        .get(index)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX vdW pair radius table index {index} is out of bounds"
            ))
        })
}

fn gxtb_mfx_vdw_pair_table_index(zi: usize, zj: usize) -> Option<usize> {
    if zi == 0 || zj == 0 || zi > gxtb_param_data::MAX_ELEM || zj > gxtb_param_data::MAX_ELEM {
        return None;
    }
    let (large, small) = if zi > zj { (zi, zj) } else { (zj, zi) };
    Some(small + large * (large - 1) / 2 - 1)
}

fn gxtb_mfx_param_element_index(atomic_number: usize) -> Option<usize> {
    if (1..=gxtb_param_data::MAX_ELEM).contains(&atomic_number) {
        Some(atomic_number - 1)
    } else {
        None
    }
}

fn gxtb_mfx_element_index(atomic_number: usize) -> Option<usize> {
    if (1..=gxtb_xtb_param_data::MAX_ELEM).contains(&atomic_number) {
        Some(atomic_number - 1)
    } else {
        None
    }
}

fn gxtb_mfx_shell_index(atomic_number: usize, shell: usize) -> Option<(usize, usize)> {
    let z0 = gxtb_mfx_element_index(atomic_number)?;
    if shell < gxtb_xtb_param_data::NSHELL[z0] && shell < gxtb_xtb_param_data::MAX_SHELL {
        Some((z0, shell))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;
    use crate::basis::BasisSet;
    use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
    use crate::xtb::gxtb::{GxtbModel, GxtbPrescfInput};
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use ndarray::{array, Array2};
    use std::fs;
    use std::path::PathBuf;

    #[derive(Debug, serde::Deserialize)]
    struct GxtbKfockFixture {
        nao: usize,
        density: Vec<Vec<Real>>,
        overlap: Vec<Vec<Real>>,
        ao_fock_cache: Vec<Vec<Real>>,
    }

    fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{label}: got {actual:.16e}, expected {expected:.16e}, diff {diff:.3e}, tol {tol:.3e}"
        );
    }

    fn gxtb_fixture_file(path: &[&str]) -> PathBuf {
        let mut root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
        for segment in path {
            root.push(segment);
        }
        root
    }

    fn load_gxtb_kfock_fixture() -> GxtbKfockFixture {
        let path = gxtb_fixture_file(&["water", "mfx_get_kfock_call2.json"]);
        let payload = fs::read_to_string(path).expect("read g-xTB get_kfock fixture");
        serde_json::from_str(&payload).expect("parse g-xTB get_kfock fixture")
    }

    fn matrix_from_rows(rows: &[Vec<Real>], n: usize, label: &str) -> Array2<Real> {
        assert_eq!(rows.len(), n, "{label} row count");
        let mut values = Vec::with_capacity(n * n);
        for (row_idx, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), n, "{label} column count at row {row_idx}");
            values.extend_from_slice(row);
        }
        Array2::from_shape_vec((n, n), values).unwrap()
    }

    fn assert_matrix_close(
        label: &str,
        actual: &Array2<Real>,
        expected: &Array2<Real>,
        tolerance: Real,
    ) {
        assert_eq!(actual.dim(), expected.dim(), "{label} dimensions");
        let mut max_diff = 0.0;
        let mut max_pos = (0, 0);
        for row in 0..actual.nrows() {
            for col in 0..actual.ncols() {
                let diff = (actual[[row, col]] - expected[[row, col]]).abs();
                if diff > max_diff {
                    max_diff = diff;
                    max_pos = (row, col);
                }
            }
        }
        assert!(
            max_diff <= tolerance,
            "{label}: max diff {max_diff:.16e} at ({}, {}), actual={:.16e}, expected={:.16e}, tolerance={tolerance:.1e}",
            max_pos.0,
            max_pos.1,
            actual[[max_pos.0, max_pos.1]],
            expected[[max_pos.0, max_pos.1]]
        );
    }

    fn water_structure_for_binary_kfock_fixture() -> Structure {
        Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap()
    }

    fn water_prescf_basis_for_binary_kfock_fixture() -> (Structure, GxtbModel, BasisSet) {
        let structure = water_structure_for_binary_kfock_fixture();
        let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
        let positions = model
            .positions_from_structure(&structure)
            .expect("lower water positions");
        let translations = array![[0.0, 0.0, 0.0]];
        let mut cache = model.new_cache();
        model
            .solve_eeqbc2025(
                GxtbPrescfInput {
                    positions: positions.view(),
                    translations: translations.view(),
                    external_potential: None,
                    total_charge: 0.0,
                },
                &mut cache,
            )
            .expect("solve g-xTB EEQBC");
        let d4s_rev_cn = [0.0, 0.0, 0.0];
        let state = model
            .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
                &structure,
                translations.view(),
                &d4s_rev_cn,
                &cache,
            )
            .expect("build production g-xTB pre-SCF state");
        let basis = model
            .h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
            .expect("lower g-xTB H0 q-vSZP basis");
        (structure, model, basis)
    }

    #[test]
    fn mfx_average_matches_si_eq_150() {
        let actual = mfx_average(4.0, 9.0, 2.0);
        let expected = 72.0 / 13.0;
        assert_close("SI Eq. 150 f_avg", actual, expected, 1.0e-15);
    }

    #[test]
    fn mfx_fock_matches_si_eq_153_for_two_ao_case() {
        let overlap = array![[1.0, 0.2], [0.2, 1.0]];
        let density = array![[0.8, 0.1], [0.1, 0.4]];
        let gamma = array![[0.7, 0.3], [0.3, 0.6]];

        let fock = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();

        assert_close("MFX F(0,0)", fock[[0, 0]], -0.2938, 1.0e-13);
        assert_close("MFX F(0,1)", fock[[0, 1]], -0.07395, 1.0e-13);
        assert_close("MFX F(1,0)", fock[[1, 0]], -0.07395, 1.0e-13);
        assert_close("MFX F(1,1)", fock[[1, 1]], -0.1366, 1.0e-13);

        let energy = mfx_energy_from_fock(fock.view(), density.view()).unwrap();
        assert_close(
            "SI Eq. 152 MFX energy",
            energy,
            -0.15223500000000004,
            1.0e-13,
        );
    }

    #[test]
    fn mfx_dense_fock_contribution_adds_eq_153_matrix_and_energy() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.1],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![0.9],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
            ],
        )
        .unwrap();
        let overlap = array![[1.0, 0.2], [0.2, 1.0]];
        let density = array![[0.8, 0.1], [0.1, 0.4]];
        let gamma = array![[0.7, 0.3], [0.3, 0.6]];
        let densities = vec![density.clone()];
        let mut fock = vec![array![[0.05, 0.01], [0.01, -0.02]]];

        let mut contribution = GxtbMfxDenseFock::from_ao_gamma(gamma.clone()).unwrap();
        let expected_delta = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();
        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                },
                &mut fock,
            )
            .unwrap();

        for ((actual, base), delta) in fock[0]
            .iter()
            .zip([0.05, 0.01, 0.01, -0.02])
            .zip(expected_delta.iter())
        {
            assert_close(
                "MFX dense Fock contribution",
                actual - base,
                *delta,
                1.0e-13,
            );
        }

        let energy = contribution
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &overlap,
                density: &densities,
                nspin: 1,
            })
            .unwrap();
        assert_close(
            "MFX dense contribution energy",
            energy,
            mfx_energy_from_fock(expected_delta.view(), density.view()).unwrap(),
            1.0e-13,
        );
    }

    #[test]
    fn ofx_dense_fock_contribution_adds_eq_159_matrix_and_energy() {
        let structure =
            Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.4],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.8],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ]],
        )
        .unwrap();
        let overlap = array![
            [1.0, 0.12, -0.04, 0.07],
            [0.12, 1.0, 0.21, -0.16],
            [-0.04, 0.21, 1.0, 0.19],
            [0.07, -0.16, 0.19, 1.0]
        ];
        let density = array![
            [0.8, 0.1, -0.2, 0.05],
            [0.1, 0.6, 0.03, -0.04],
            [-0.2, 0.03, 0.7, 0.08],
            [0.05, -0.04, 0.08, 0.5]
        ];
        let lambda = array![
            [0.0, 0.4, 0.5, 0.6],
            [0.4, 1.1, 0.2, 0.3],
            [0.5, 0.2, 1.2, 0.25],
            [0.6, 0.3, 0.25, 1.3]
        ];
        let densities = vec![density.clone()];
        let mut fock = vec![array![
            [0.03, 0.01, 0.02, -0.04],
            [0.01, -0.02, 0.04, 0.05],
            [0.02, 0.04, 0.06, -0.01],
            [-0.04, 0.05, -0.01, 0.07]
        ]];

        let dual_density = ofx_dual_density(overlap.view(), density.view()).unwrap();
        let expected_delta =
            ofx_fock_from_dual_density(&basis, overlap.view(), dual_density.view(), lambda.view())
                .unwrap();
        let expected_energy =
            ofx_energy_from_dual_density(&basis, dual_density.view(), lambda.view()).unwrap();
        let base_fock = fock[0].clone();

        let mut contribution = GxtbOfxDenseFock::from_lambda(lambda.clone()).unwrap();
        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                },
                &mut fock,
            )
            .unwrap();

        for ((actual, base), delta) in fock[0]
            .iter()
            .zip(base_fock.iter())
            .zip(expected_delta.iter())
        {
            assert_close(
                "OFX dense Fock contribution",
                actual - base,
                *delta,
                1.0e-13,
            );
        }

        let energy = contribution
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &overlap,
                density: &densities,
                nspin: 1,
            })
            .unwrap();
        assert_close(
            "OFX dense contribution energy",
            energy,
            expected_energy,
            1.0e-13,
        );
    }

    #[test]
    fn mfx_ofx_dense_fock_contribution_adds_verified_exchange_terms() {
        let structure =
            Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.4],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.8],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ]],
        )
        .unwrap();
        let overlap = array![
            [1.0, 0.12, -0.04, 0.07],
            [0.12, 1.0, 0.21, -0.16],
            [-0.04, 0.21, 1.0, 0.19],
            [0.07, -0.16, 0.19, 1.0]
        ];
        let density = array![
            [0.8, 0.1, -0.2, 0.05],
            [0.1, 0.6, 0.03, -0.04],
            [-0.2, 0.03, 0.7, 0.08],
            [0.05, -0.04, 0.08, 0.5]
        ];
        let gamma = array![
            [0.7, 0.3, 0.35, 0.4],
            [0.3, 0.6, 0.45, 0.5],
            [0.35, 0.45, 0.65, 0.55],
            [0.4, 0.5, 0.55, 0.75]
        ];
        let lambda = array![
            [0.0, 0.4, 0.5, 0.6],
            [0.4, 1.1, 0.2, 0.3],
            [0.5, 0.2, 1.2, 0.25],
            [0.6, 0.3, 0.25, 1.3]
        ];
        let densities = vec![density.clone()];
        let mut fock = vec![array![
            [0.03, 0.01, 0.02, -0.04],
            [0.01, -0.02, 0.04, 0.05],
            [0.02, 0.04, 0.06, -0.01],
            [-0.04, 0.05, -0.01, 0.07]
        ]];

        let expected_mfx = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();
        let dual_density = ofx_dual_density(overlap.view(), density.view()).unwrap();
        let expected_ofx =
            ofx_fock_from_dual_density(&basis, overlap.view(), dual_density.view(), lambda.view())
                .unwrap();
        let expected_energy = mfx_energy_from_fock(expected_mfx.view(), density.view()).unwrap()
            + ofx_energy_from_dual_density(&basis, dual_density.view(), lambda.view()).unwrap();
        let base_fock = fock[0].clone();

        let mut contribution = GxtbMfxOfxDenseFock::new(
            GxtbMfxDenseFock::from_ao_gamma(gamma.clone()).unwrap(),
            GxtbOfxDenseFock::from_lambda(lambda.clone()).unwrap(),
        )
        .unwrap();
        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                },
                &mut fock,
            )
            .unwrap();

        for ((actual, base), (mfx, ofx)) in fock[0]
            .iter()
            .zip(base_fock.iter())
            .zip(expected_mfx.iter().zip(expected_ofx.iter()))
        {
            assert_close(
                "combined MFX+OFX dense Fock contribution",
                actual - base,
                *mfx + *ofx,
                1.0e-13,
            );
        }

        let energy = contribution
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &overlap,
                density: &densities,
                nspin: 1,
            })
            .unwrap();
        assert_close(
            "combined MFX+OFX dense contribution energy",
            energy,
            expected_energy,
            1.0e-13,
        );
    }

    #[test]
    #[ignore = "strict full get_kfock cache parity waits for recovered descriptor producers that map SCF density/overlap into the Hadamard source chain"]
    fn gxtb_default_dense_fock_matches_binary_get_kfock_water_call2_cache() {
        let fixture = load_gxtb_kfock_fixture();
        let (structure, _model, basis) = water_prescf_basis_for_binary_kfock_fixture();
        assert_eq!(basis.nao(), fixture.nao, "g-xTB water AO count");
        let density = matrix_from_rows(&fixture.density, fixture.nao, "binary get_kfock density");
        let overlap = matrix_from_rows(&fixture.overlap, fixture.nao, "binary get_kfock overlap");
        let expected = matrix_from_rows(
            &fixture.ao_fock_cache,
            fixture.nao,
            "binary get_kfock AO Fock cache",
        );
        let densities = vec![density];
        let mut actual = vec![Array2::zeros((fixture.nao, fixture.nao))];
        let mut contribution =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build default g-xTB MFX+OFX dense Fock");

        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                },
                &mut actual,
            )
            .expect("assemble default g-xTB dense Fock");

        assert_matrix_close(
            "default g-xTB dense Fock against binary get_kfock water call 2",
            &actual[0],
            &expected,
            1.0e-8,
        );
    }

    #[test]
    fn combined_exchange_exposes_zero_scaled_recovered_kfock_branch() {
        let contribution = GxtbMfxOfxDenseFock::new(
            GxtbMfxDenseFock::from_ao_gamma(array![[0.7]]).unwrap(),
            GxtbOfxDenseFock::from_lambda(array![[0.0]]).unwrap(),
        )
        .unwrap();

        let inactive_terms = contribution.inactive_exchange_terms();

        assert_eq!(inactive_terms.len(), 1);
        assert_eq!(
            inactive_terms[0].name,
            "recovered get_kfock Hadamard clusters"
        );
        assert_close(
            "inactive get_kfock Hadamard scale",
            inactive_terms[0].scale,
            GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE,
            0.0,
        );
        assert!(
            inactive_terms[0].reason.contains("source-producer"),
            "inactive term reason should identify the unresolved source-producer chain"
        );
    }
}
