/// Named scalar pieces of the g-xTB dense exchange boundary.
///
/// The public parity probe needs to compare the binary restart density against
/// the Rust SCF density without exposing the crate-internal dense-Fock driver
/// input type.  `mfx` and `ofx` are the paper-owned SI Secs. 1.15-1.16 scalar
/// energies.  `recovered_kfock_hadamard` is the diagnostic
/// `0.5 * Tr(P K_recovered)` contraction of the binary-recovered AO-Fock
/// helper.  `total` preserves the runtime scalar used by the dense-Fock driver,
/// while `total_without_recovered_kfock` gives the paper MFX/OFX subtotal used
/// to audit scalar ownership against binary fixed-density output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbDenseExchangeEnergy {
    pub mfx: Real,
    pub mfx_same_center: Real,
    pub mfx_offsite: Real,
    pub ofx: Real,
    pub ofx_offdiagonal_pair: Real,
    pub ofx_rotational_shell: Real,
    pub same_center_onsite_handoff: Real,
    pub recovered_kfock_hadamard: Real,
    pub total: Real,
    pub total_without_recovered_kfock: Real,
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

/// Reviewed intermediate AO-Fock descriptor owner from finite `get_kfock`.
///
/// This contract names the changed working AO-Fock descriptor family separately
/// from the final AO-cache descriptor family. The ARM64 water call-2 LLDB
/// fixture pins the concrete aliases and stack owner, while the x64
/// `get_kfock` decompile shows post-cluster3 target arithmetic based on
/// descriptor field `0x3b0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockWorkingAoFockDeltaContract {
    pub fixture_name: &'static str,
    pub binary_family: &'static str,
    pub get_kfock_symbol: &'static str,
    pub x64_get_kfock_entry_address_hex: &'static str,
    pub source_descriptor_name: &'static str,
    pub source_descriptor_offset: usize,
    pub cache_scan_aliases: &'static [&'static str],
    pub final_ao_cache_aliases: &'static [&'static str],
    pub stack_owner_descriptor_name: &'static str,
    pub stack_owner_value_offset_doubles: usize,
    pub stack_owner_base_address_hex: &'static str,
    pub working_base_address_hex: &'static str,
    pub stack_layout_signed_offset: isize,
    pub stack_layout_element_length: usize,
    pub stack_layout_rank: usize,
    pub stack_layout_type_code: usize,
    pub stack_layout_dimension_triplets: &'static [[u64; 3]],
    pub observed_delta_entries: &'static [(usize, usize, Real)],
    pub x64_target_arithmetic_summary: &'static str,
    pub si_context: &'static str,
}

const GXTB_KFOCK_WORKING_AO_FOCK_DELTA_CONTRACT: GxtbKfockWorkingAoFockDeltaContract =
    GxtbKfockWorkingAoFockDeltaContract {
        fixture_name: "water mfx get_kfock call 2",
        binary_family: "ARM64 LLDB capture with x64 get_kfock descriptor arithmetic",
        get_kfock_symbol: "tblite_exchange_fock_mp_get_kfock_.a",
        x64_get_kfock_entry_address_hex: "0x1bc0570",
        source_descriptor_name: "cache_ao_fock_0x3b0",
        source_descriptor_offset: 0x3b0,
        cache_scan_aliases: &[
            "cache_plus_0x388",
            "cache_plus_0x398",
            "cache_plus_0x3b0",
            "cache_plus_0x3d8",
        ],
        final_ao_cache_aliases: &[
            "cache_plus_0x318",
            "cache_plus_0x328",
            "cache_plus_0x340",
            "cache_plus_0x368",
        ],
        stack_owner_descriptor_name: "sp_plus_0x68",
        stack_owner_value_offset_doubles: 4,
        stack_owner_base_address_hex: "0x8c4c00d60",
        working_base_address_hex: "0x8c4c00d80",
        stack_layout_signed_offset: -1,
        stack_layout_element_length: 8,
        stack_layout_rank: 1,
        stack_layout_type_code: 3,
        stack_layout_dimension_triplets: &[[8, 1, 1]],
        observed_delta_entries: &[
            (0, 0, 2.361_044_686_018_306_7e-2),
            (0, 1, 2.416_402_484_127_731_8e-2),
        ],
        x64_target_arithmetic_summary:
            "post-cluster3 x64 slices form targets from descriptor[0x3b0] plus row/column byte strides",
        si_context:
            "working AO-Fock delta is binary descriptor ownership below SI Eq. 153/159 and is not the final AO-cache correction",
    };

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

/// Reviewed descriptor owner for the intermediate working AO-Fock delta.
pub fn gxtb_get_kfock_working_ao_fock_delta_contract(
) -> &'static GxtbKfockWorkingAoFockDeltaContract {
    &GXTB_KFOCK_WORKING_AO_FOCK_DELTA_CONTRACT
}
