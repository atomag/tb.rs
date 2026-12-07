//! Compile-time decoding of raw little-endian `f64` tables.
//!
//! Large generated tables are stored as `.bin` files of little-endian `f64`
//! values and embedded with `include_bytes!`. Decoding runs during constant
//! evaluation, so each table stays a `static` array with no runtime cost and
//! every value keeps its exact bit pattern. A file whose length does not match
//! the declared shape fails the build.

const fn value(bytes: &[u8], index: usize) -> f64 {
    let i = 8 * index;
    f64::from_le_bytes([
        bytes[i],
        bytes[i + 1],
        bytes[i + 2],
        bytes[i + 3],
        bytes[i + 4],
        bytes[i + 5],
        bytes[i + 6],
        bytes[i + 7],
    ])
}

/// Decodes `R` rows of `C` values, row-major.
pub(crate) const fn matrix<const R: usize, const C: usize>(bytes: &[u8]) -> [[f64; C]; R] {
    assert!(
        bytes.len() == 8 * R * C,
        "table file length does not match its shape"
    );
    let mut out = [[0.0; C]; R];
    let mut r = 0;
    while r < R {
        let mut c = 0;
        while c < C {
            out[r][c] = value(bytes, r * C + c);
            c += 1;
        }
        r += 1;
    }
    out
}
