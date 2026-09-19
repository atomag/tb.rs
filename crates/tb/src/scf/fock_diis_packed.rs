//! Upper-triangle, row-major storage for symmetric full-Fock DIIS.
use super::validate_fock_channels;
use crate::error::{Error, Result};
use ndarray::{Array1, Array2};

pub(super) fn len(n: usize) -> usize {
    n.checked_add(1)
        .and_then(|next| n.checked_mul(next))
        .map(|x| x / 2)
        .expect("Fock DIIS triangular extent overflows usize")
}

pub(super) fn pack(focks: &[Array2<f64>], spin: usize, output: &mut Array1<f64>) -> Result<()> {
    let n = validate_fock_channels(focks, spin)?;
    let triangle = len(n);
    if output.len() != spin * triangle {
        return Err(Error::InvalidInput(
            "symmetric DIIS packing extent mismatch".into(),
        ));
    }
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
            for col in row..n {
                let value = matrix[[row, col]];
                let reverse = matrix[[col, row]];
                if !value.is_finite()
                    || !reverse.is_finite()
                    || (value - reverse).abs()
                        > 16.0 * f64::EPSILON * value.abs().max(reverse.abs()).max(1.0)
                {
                    return Err(Error::InvalidInput(
                        "Fock DIIS requires finite symmetric Fock matrices".into(),
                    ));
                }
                destination[k] = value;
                k += 1;
            }
        }
    }
    Ok(())
}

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
    for (matrix, source) in focks
        .iter_mut()
        .take(spin)
        .zip(input.as_slice().unwrap().chunks_exact(triangle))
    {
        let mut k = 0;
        for row in 0..n {
            for col in row..n {
                matrix[[row, col]] = source[k];
                matrix[[col, row]] = source[k];
                k += 1;
            }
        }
    }
    Ok(())
}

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
    fn triangular_pack_rejects_asymmetry_nonfinite_and_wrong_shape() {
        let mut packed = Array1::zeros(3);
        for bad in [f64::NAN, f64::INFINITY, 0.5] {
            let mut matrix = Array2::eye(2);
            matrix[[0, 1]] = bad;
            assert!(pack(&[matrix], 1, &mut packed).is_err());
        }
        assert!(pack(&[Array2::eye(3)], 1, &mut packed).is_err());
    }
}
