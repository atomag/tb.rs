//! Upper-triangle, row-major storage for symmetric full-Fock DIIS.
use super::validate_fock_channels;
use crate::error::{Error, Result};
use ndarray::{s, Array1, Array2};

pub(super) fn len(n: usize) -> usize {
    n.checked_add(1)
        .and_then(|next| n.checked_mul(next))
        .map(|x| x / 2)
        .expect("Fock DIIS triangular extent overflows usize")
}

fn validate_packing(
    focks: &[Array2<f64>],
    spin: usize,
    packed_len: usize,
) -> Result<(usize, usize)> {
    let n = validate_fock_channels(focks, spin)?;
    let triangle = len(n);
    if packed_len != spin * triangle {
        return Err(Error::InvalidInput(
            "symmetric DIIS packing extent mismatch".into(),
        ));
    }
    Ok((n, triangle))
}

/// Copy the upper triangle of each channel, row by row. Callers own the
/// symmetric (or upper-stored) Fock convention; the lower triangle is not read.
pub(super) fn pack(focks: &[Array2<f64>], spin: usize, output: &mut Array1<f64>) -> Result<()> {
    let (n, triangle) = validate_packing(focks, spin, output.len())?;
    if triangle == 0 {
        return Ok(());
    }
    for (matrix, destination) in focks
        .iter()
        .take(spin)
        .zip(output.as_slice_mut().unwrap().chunks_exact_mut(triangle))
    {
        let mut k = 0;
        for row in 0..n {
            let width = n - row;
            let target = &mut destination[k..k + width];
            let source = matrix.slice(s![row, row..]);
            match source.as_slice() {
                Some(values) => target.copy_from_slice(values),
                None => target
                    .iter_mut()
                    .zip(source.iter())
                    .for_each(|(t, v)| *t = *v),
            }
            k += width;
        }
    }
    Ok(())
}

/// Start of packed row `row` in an `n`-AO upper triangle.
#[inline]
fn row_start(n: usize, row: usize) -> usize {
    row * n - row * row.saturating_sub(1) / 2
}

/// Write each full symmetric channel once from the packed upper triangle.
/// Row tiles own disjoint output rows; the lower part of a tile is a tiled
/// transpose read from packed rows. Pure copies, so any worker count gives
/// the same matrix.
pub(super) fn unpack(input: &Array1<f64>, focks: &mut [Array2<f64>], spin: usize) -> Result<()> {
    let n = validate_fock_channels(focks, spin)?;
    let triangle = len(n);
    if input.len() != spin * triangle {
        return Err(Error::InvalidInput(
            "symmetric DIIS unpacking extent mismatch".into(),
        ));
    }
    if triangle == 0 {
        return Ok(());
    }
    let input = input.as_slice().unwrap();
    let mut items = Vec::new();
    for (matrix, source) in focks.iter_mut().take(spin).zip(input.chunks_exact(triangle)) {
        if !matrix.is_standard_layout() {
            let mut k = 0;
            for row in 0..n {
                for col in row..n {
                    matrix[[row, col]] = source[k];
                    matrix[[col, row]] = source[k];
                    k += 1;
                }
            }
            continue;
        }
        let data = matrix.as_slice_mut().expect("standard-layout Fock");
        for (tile, slab) in data.chunks_mut(MIRROR_TILE * n).enumerate() {
            items.push((source, tile * MIRROR_TILE, slab));
        }
    }
    let workers = crate::parallel::thread_count(items.len(), spin * n * n, 1 << 15);
    crate::parallel::map_dynamic(items, workers, |_, (source, first, slab)| {
        let last = first + slab.len() / n;
        for row in first..last {
            let start = row_start(n, row);
            slab[(row - first) * n + row..(row - first + 1) * n]
                .copy_from_slice(&source[start..start + n - row]);
        }
        for col_block in (0..last).step_by(MIRROR_TILE) {
            for col in col_block..(col_block + MIRROR_TILE).min(last) {
                // Packed row `col` holds (col, row) at offset `row - col`.
                let base = row_start(n, col) - col;
                for row in first.max(col + 1)..last {
                    slab[(row - first) * n + col] = source[base + row];
                }
            }
        }
    });
    Ok(())
}

/// One pass of the Fock-DIIS observation: `error = F - previous` over the
/// upper triangle, optionally copying `F` and `error` into history slots.
/// Returns the full Frobenius norm squared of `error` (off-diagonal weight
/// two), summed over fixed row chunks in chunk order so the bits do not
/// depend on the worker count.
pub(super) fn observe(
    focks: &[Array2<f64>],
    spin: usize,
    previous: &Array1<f64>,
    error: &mut Array1<f64>,
    fock_copy: Option<&mut Array1<f64>>,
    error_copy: Option<&mut Array1<f64>>,
) -> Result<f64> {
    const ROW_CHUNKS: usize = 32;
    let n = validate_fock_channels(focks, spin)?;
    let triangle = len(n);
    let total = spin * triangle;
    if previous.len() != total
        || error.len() != total
        || fock_copy.as_ref().is_some_and(|copy| copy.len() != total)
        || error_copy.as_ref().is_some_and(|copy| copy.len() != total)
    {
        return Err(Error::InvalidInput(
            "symmetric DIIS observation extent mismatch".into(),
        ));
    }
    if triangle == 0 {
        return Ok(0.0);
    }
    let previous = previous.as_slice().unwrap();
    let mut error_rest = error.as_slice_mut().unwrap();
    let mut fock_rest = fock_copy.map(|copy| copy.as_slice_mut().unwrap());
    let mut copy_rest = error_copy.map(|copy| copy.as_slice_mut().unwrap());
    let mut items = Vec::with_capacity(spin * ROW_CHUNKS);
    for channel in 0..spin {
        for chunk in 0..ROW_CHUNKS {
            let rows = crate::parallel::chunk_range(n, ROW_CHUNKS, chunk);
            let start = channel * triangle + row_start(n, rows.start);
            let width = row_start(n, rows.end) - row_start(n, rows.start);
            let (error, tail) = std::mem::take(&mut error_rest).split_at_mut(width);
            error_rest = tail;
            let fock = fock_rest.as_mut().map(|rest| {
                let (head, tail) = std::mem::take(rest).split_at_mut(width);
                *rest = tail;
                head
            });
            let copy = copy_rest.as_mut().map(|rest| {
                let (head, tail) = std::mem::take(rest).split_at_mut(width);
                *rest = tail;
                head
            });
            items.push((channel, rows, &previous[start..start + width], error, fock, copy));
        }
    }
    let workers = crate::parallel::thread_count(items.len(), total, 1 << 15);
    let partials = crate::parallel::map_dynamic(
        items,
        workers,
        |_, (channel, rows, previous, error, mut fock, mut copy)| {
            let mut sum = 0.0;
            let mut k = 0;
            let mut buffer = Vec::new();
            for row in rows {
                let width = n - row;
                let source = focks[channel].slice(s![row, row..]);
                let source = match source.as_slice() {
                    Some(values) => values,
                    None => {
                        buffer.clear();
                        buffer.extend(source.iter().copied());
                        &buffer[..]
                    }
                };
                let range = k..k + width;
                for ((e, value), old) in error[range.clone()]
                    .iter_mut()
                    .zip(source)
                    .zip(&previous[range.clone()])
                {
                    *e = *value - *old;
                }
                if let Some(fock) = fock.as_deref_mut() {
                    fock[range.clone()].copy_from_slice(source);
                }
                if let Some(copy) = copy.as_deref_mut() {
                    copy[range.clone()].copy_from_slice(&error[range.clone()]);
                }
                sum += error[k] * error[k];
                let offdiag: f64 = error[k + 1..k + width].iter().map(|e| e * e).sum();
                sum += 2.0 * offdiag;
                k += width;
            }
            sum
        },
    );
    Ok(partials.into_iter().fold(0.0, |total, part| total + part))
}

/// Output rows per unpack work item.
const MIRROR_TILE: usize = 64;

/// Keep the serial reduction order of `dot` for the returned-state convergence check.
pub(super) fn difference_norm2(
    focks: &[Array2<f64>],
    spin: usize,
    previous: &Array1<f64>,
) -> Result<f64> {
    let (n, _) = validate_packing(focks, spin, previous.len())?;
    let mut previous = previous.iter();
    let mut sum = 0.0;
    for matrix in focks.iter().take(spin) {
        for row in 0..n {
            let upper = matrix.slice(s![row, row..]);
            let mut differences = upper.iter().zip(previous.by_ref()).map(|(a, b)| a - b);
            let diagonal = differences.next().unwrap();
            sum += diagonal * diagonal;
            let offdiag: f64 = differences.map(|d| d * d).sum();
            sum += 2.0 * offdiag;
        }
    }
    Ok(sum)
}

#[cfg(test)]
/// Full Frobenius inner product: diagonal weight one, off-diagonal weight two.
pub(super) fn dot(lhs: &Array1<f64>, rhs: &Array1<f64>, n: usize, spin: usize) -> f64 {
    let triangle = len(n);
    debug_assert_eq!(lhs.len(), spin * triangle);
    debug_assert_eq!(rhs.len(), spin * triangle);
    let (lhs, rhs) = (lhs.as_slice().unwrap(), rhs.as_slice().unwrap());
    let mut sum = 0.0;
    let mut k = 0;
    for _ in 0..spin {
        for row in 0..n {
            sum += lhs[k] * rhs[k];
            k += 1;
            let end = k + n - row - 1;
            let offdiag: f64 = lhs[k..end]
                .iter()
                .zip(&rhs[k..end])
                .map(|(a, b)| a * b)
                .sum();
            sum += 2.0 * offdiag;
            k = end;
        }
    }
    sum
}

/// Full Frobenius inner products of `rhs` with each `lhs` vector, in one pass
/// over `rhs`. Rows are split into fixed chunks whose partial sums are added
/// in chunk order, so the result does not depend on the worker count.
pub(super) fn dots_with(
    lhs: &[Array1<f64>],
    rhs: &Array1<f64>,
    n: usize,
    spin: usize,
    output: &mut [f64],
) {
    const ROW_CHUNKS: usize = 32;
    debug_assert_eq!(lhs.len(), output.len());
    let triangle = len(n);
    let rhs = rhs.as_slice().unwrap();
    let lhs: Vec<&[f64]> = lhs.iter().map(|vector| vector.as_slice().unwrap()).collect();
    let items = spin * ROW_CHUNKS;
    let workers = crate::parallel::thread_count(items, spin * triangle * lhs.len(), 1 << 15);
    let partials = crate::parallel::map_chunks(items, workers, |item| {
        let rows = crate::parallel::chunk_range(n, ROW_CHUNKS, item % ROW_CHUNKS);
        let first = rows.start;
        let mut k = (item / ROW_CHUNKS) * triangle + first * n - first * first.saturating_sub(1) / 2;
        let mut sums = vec![0.0; lhs.len()];
        for row in rows {
            let end = k + n - row;
            let diagonal = rhs[k];
            let offdiag_rhs = &rhs[k + 1..end];
            for (sum, vector) in sums.iter_mut().zip(&lhs) {
                *sum += vector[k] * diagonal;
                let offdiag: f64 = vector[k + 1..end]
                    .iter()
                    .zip(offdiag_rhs)
                    .map(|(a, b)| a * b)
                    .sum();
                *sum += 2.0 * offdiag;
            }
            k = end;
        }
        sums
    });
    output.iter_mut().for_each(|value| *value = 0.0);
    for partial in partials {
        for (value, part) in output.iter_mut().zip(partial) {
            *value += part;
        }
    }
}

#[cfg(test)]
pub(super) fn dense_column_major(input: &Array1<f64>, n: usize, spin: usize) -> Array1<f64> {
    let mut matrices = vec![Array2::zeros((n, n)); spin];
    unpack(input, &mut matrices, spin).unwrap();
    super::pack_spin_major_column_major_fock(&matrices, spin).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangular_roundtrip_and_weighted_gram_match_full_fock() {
        for n in [1, 2, 7, 17] {
            for spin in [1, 2] {
                let focks: Vec<_> = (0..spin)
                    .map(|s| {
                        Array2::from_shape_fn((n, n), |(r, c)| {
                            (s * 101 + r.min(c) * 19 + r.max(c) * 7) as f64 / 32.0
                        })
                    })
                    .collect();
                let mut packed = Array1::zeros(spin * len(n));
                pack(&focks, spin, &mut packed).unwrap();
                let mut unpacked = vec![Array2::zeros((n, n)); spin];
                unpack(&packed, &mut unpacked, spin).unwrap();
                assert_eq!(focks, unpacked);
                let full = super::super::pack_spin_major_column_major_fock(&focks, spin).unwrap();
                assert_eq!(dot(&packed, &packed, n, spin), full.dot(&full));
                assert_eq!(packed.len() * 8, spin * n * (n + 1) * 4);
            }
        }
    }

    #[test]
    fn fused_passes_match_serial_forms_across_tile_edges() {
        let n = 131;
        let vectors: Vec<Array1<f64>> = (0..4)
            .map(|v| Array1::from_shape_fn(2 * len(n), |k| ((k * 7 + v * 13) % 23) as f64 / 9.0 - 1.0))
            .collect();
        let mut fused = vec![0.0; 3];
        dots_with(&vectors[..3], &vectors[3], n, 2, &mut fused);
        for (i, value) in fused.iter().enumerate() {
            let serial = dot(&vectors[i], &vectors[3], n, 2);
            assert!((value - serial).abs() <= 1e-12 * serial.abs().max(1.0));
        }
        let mut unpacked = vec![Array2::zeros((n, n)); 2];
        unpack(&vectors[0], &mut unpacked, 2).unwrap();
        let mut k = 0;
        for matrix in &unpacked {
            for row in 0..n {
                for col in row..n {
                    assert_eq!(matrix[[row, col]], vectors[0][k]);
                    assert_eq!(matrix[[col, row]], vectors[0][k]);
                    k += 1;
                }
            }
        }
        let (mut error, mut fock_copy, mut error_copy) =
            (Array1::zeros(2 * len(n)), Array1::zeros(2 * len(n)), Array1::zeros(2 * len(n)));
        let norm2 = observe(
            &unpacked,
            2,
            &vectors[1],
            &mut error,
            Some(&mut fock_copy),
            Some(&mut error_copy),
        )
        .unwrap();
        assert_eq!(fock_copy, vectors[0]);
        assert_eq!(error, &vectors[0] - &vectors[1]);
        assert_eq!(error_copy, error);
        let serial = dot(&error, &error, n, 2);
        assert!((norm2 - serial).abs() <= 1e-12 * serial);
    }
}
