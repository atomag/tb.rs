use super::*;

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

