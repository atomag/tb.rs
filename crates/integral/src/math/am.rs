//! Angular-momentum bookkeeping: Cartesian component counts and orderings.
//!
//! ## Cartesian ordering convention
//!
//! For a shell of angular momentum `l`, the `(l+1)(l+2)/2` Cartesian components
//! `(lx, ly, lz)` with `lx + ly + lz = l` are enumerated with `lx` descending in
//! the outer loop and `ly` descending in the inner loop. Examples:
//!
//! - `p`: `x, y, z`
//! - `d`: `xx, xy, xz, yy, yz, zz`
//! - `f`: `xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz`

use std::sync::OnceLock;

/// Covers every degree used by the one- and two-electron engines
/// (`4 * engine::os::MAX_L`).  Keeping this constant in the dependency-free
/// angular-momentum layer avoids a math -> engine module dependency.
const MAX_CACHED_CART_L: usize = 24;

/// Number of Cartesian components for angular momentum `l`: `(l+1)(l+2)/2`.
#[must_use]
pub const fn n_cart(l: usize) -> usize {
    (l + 1) * (l + 2) / 2
}

/// Cartesian power triplets `(lx, ly, lz)` for shell `l`, in the canonical order.
///
/// See the module docs for the exact ordering.
#[must_use]
pub fn cart_components(l: usize) -> Vec<[usize; 3]> {
    let mut out = Vec::with_capacity(n_cart(l));
    for lx in (0..=l).rev() {
        for ly in (0..=(l - lx)).rev() {
            out.push([lx, ly, l - lx - ly]);
        }
    }
    out
}

/// Index of the Cartesian component `[lx, ly, lz]` within [`cart_components`]`(l)`
/// for `l = lx + ly + lz`, in the canonical ordering.
///
/// Closed form for the ordering (`lx` descending outer, `ly` descending inner):
/// the components with a larger `lx'` number `(l-lx)(l-lx+1)/2`, and within a
/// fixed `lx` the offset is `(l-lx) - ly = lz`, so
///
/// ```text
///   cart_index([lx, ly, lz]) = (l-lx)(l-lx+1)/2 + lz,   l = lx+ly+lz.
/// ```
///
/// This is the inverse of indexing into `cart_components(l)`:
/// `cart_components(l)[cart_index(c)] == c`. It is the placement primitive for the
/// angular-momentum raise/lower steps used by the geometric-derivative engine
/// (`∂/∂A_i χ_a = 2α·χ_{a+1_i} − a_i·χ_{a−1_i}`): the raised component
/// `a + 1_i` lands at `cart_index` in shell `l+1`, the lowered `a − 1_i` at
/// `cart_index` in shell `l-1`.
#[must_use]
pub fn cart_index(c: [usize; 3]) -> usize {
    let l = c[0] + c[1] + c[2];
    let d = l - c[0]; // = ly + lz
    d * (d + 1) / 2 + c[2]
}


/// Borrow the canonical Cartesian power triplets from process-global storage.
///
/// Integral recurrence loops revisit the same small set of angular momenta for
/// every primitive, shell pair, and periodic image.  PySCF/libcint keeps these
/// index tables in static optimizer data; this is the equivalent Rust shape and
/// removes a heap allocation from the innermost one-electron paths.
#[must_use]
pub fn cart_components_ref(l: usize) -> &'static [[usize; 3]] {
    assert!(
        l <= MAX_CACHED_CART_L,
        "cached Cartesian degree {l} exceeds {MAX_CACHED_CART_L}"
    );
    static COMPONENTS: OnceLock<Vec<Vec<[usize; 3]>>> = OnceLock::new();
    &COMPONENTS.get_or_init(|| (0..=MAX_CACHED_CART_L).map(cart_components).collect())[l]
}
