//! Compile-time decoding of raw little-endian numeric tables.
//!
//! Large generated tables are stored as `.bin` files of little-endian `f64`
//! values (or integers, for the `vector_*` integer decoders) and embedded with
//! `include_bytes!`. Decoding runs during constant evaluation, so each table
//! stays a `static` array with no runtime cost and every value keeps its exact
//! bit pattern. A file whose length does not match the declared shape fails
//! the build.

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

/// Decodes `N` values.
pub const fn vector<const N: usize>(bytes: &[u8]) -> [f64; N] {
    assert!(bytes.len() == 8 * N, "table file length does not match its shape");
    let mut out = [0.0; N];
    let mut i = 0;
    while i < N {
        out[i] = value(bytes, i);
        i += 1;
    }
    out
}

/// Decodes `R` rows of `C` values, row-major.
pub const fn matrix<const R: usize, const C: usize>(bytes: &[u8]) -> [[f64; C]; R] {
    assert!(bytes.len() == 8 * R * C, "table file length does not match its shape");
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

/// Decodes an `A x B x C` block, row-major.
pub const fn tensor<const A: usize, const B: usize, const C: usize>(
    bytes: &[u8],
) -> [[[f64; C]; B]; A] {
    assert!(bytes.len() == 8 * A * B * C, "table file length does not match its shape");
    let mut out = [[[0.0; C]; B]; A];
    let mut a = 0;
    while a < A {
        let mut b = 0;
        while b < B {
            let mut c = 0;
            while c < C {
                out[a][b][c] = value(bytes, (a * B + b) * C + c);
                c += 1;
            }
            b += 1;
        }
        a += 1;
    }
    out
}

/// Decodes `N` little-endian `u16` values.
pub const fn vector_u16<const N: usize>(bytes: &[u8]) -> [u16; N] {
    assert!(bytes.len() == 2 * N, "table file length does not match its shape");
    let mut out = [0; N];
    let mut i = 0;
    while i < N {
        out[i] = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        i += 1;
    }
    out
}

/// Decodes `N` little-endian `u32` values.
pub const fn vector_u32<const N: usize>(bytes: &[u8]) -> [u32; N] {
    assert!(bytes.len() == 4 * N, "table file length does not match its shape");
    let mut out = [0; N];
    let mut i = 0;
    while i < N {
        let j = 4 * i;
        out[i] = u32::from_le_bytes([bytes[j], bytes[j + 1], bytes[j + 2], bytes[j + 3]]);
        i += 1;
    }
    out
}

/// Decodes `N` little-endian `i32` values.
pub const fn vector_i32<const N: usize>(bytes: &[u8]) -> [i32; N] {
    assert!(bytes.len() == 4 * N, "table file length does not match its shape");
    let mut out = [0; N];
    let mut i = 0;
    while i < N {
        let j = 4 * i;
        out[i] = i32::from_le_bytes([bytes[j], bytes[j + 1], bytes[j + 2], bytes[j + 3]]);
        i += 1;
    }
    out
}
