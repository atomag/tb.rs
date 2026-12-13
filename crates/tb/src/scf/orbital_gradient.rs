use crate::error::{Error, Result};
use algebra::blas::{gemm_into, gemm_update_into};
use ndarray::{linalg::general_mat_mul, Array2, ArrayView2, ArrayViewMut2, Axis};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct OrbitalGradientStats {
    pub rms: f64,
    pub max_abs: f64,
    pub frobenius: f64,
}

impl OrbitalGradientStats {
    fn from_parts(sum_squares: f64, max_abs: f64, count: usize) -> Self {
        let frobenius = sum_squares.sqrt();
        let rms = if count == 0 {
            0.0
        } else {
            (sum_squares / count as f64).sqrt()
        };
        Self {
            rms,
            max_abs,
            frobenius,
        }
    }
}

pub(crate) fn commutator_orbital_gradient(
    fock: ArrayView2<'_, f64>,
    density: ArrayView2<'_, f64>,
    overlap: ArrayView2<'_, f64>,
) -> Result<Array2<f64>> {
    validate_square_same_shape("orbital-gradient Fock", fock, overlap.nrows())?;
    validate_square_same_shape("orbital-gradient density", density, overlap.nrows())?;
    validate_square("orbital-gradient overlap", overlap)?;

    let f_p_s = fock.dot(&density).dot(&overlap);
    Ok(&f_p_s - &f_p_s.t())
}

/// The physical operator uses the upper triangle even when an entry is zero.
/// Rejected builds still need the original lower triangle for DIIS.
fn copy_physical_fock(fock: ArrayView2<'_, f64>, mut full: ArrayViewMut2<'_, f64>) {
    for i in 0..fock.nrows() {
        full[[i, i]] = fock[[i, i]];
        for j in i + 1..fock.ncols() {
            let value = fock[[i, j]];
            full[[i, j]] = value;
            full[[j, i]] = value;
        }
    }
}

// Match the column panel width of algebra's blocked DSYGST reduction.
const OCCUPIED_PANEL: usize = 32;

/// Maximum over all occupied columns of FC - SC(C^T FC).
#[cfg(test)]
fn occupied_stationarity_max(
    fock: ArrayView2<'_, f64>,
    coefficients: ArrayView2<'_, f64>,
    overlap: ArrayView2<'_, f64>,
    occupied: usize,
) -> Result<f64> {
    occupied_stationarity_max_until(fock, coefficients, overlap, occupied, f64::INFINITY)
}

/// Return the exact maximum unless a panel already proves it exceeds `limit`.
/// In that case the returned maximum is a lower bound.
pub(super) fn occupied_stationarity_max_until(
    fock: ArrayView2<'_, f64>,
    coefficients: ArrayView2<'_, f64>,
    overlap: ArrayView2<'_, f64>,
    occupied: usize,
    limit: f64,
) -> Result<f64> {
    let n = overlap.nrows();
    validate_square("occupied overlap", overlap)?;
    validate_square_same_shape("occupied Fock", fock, n)?;
    validate_square_same_shape("occupied coefficients", coefficients, n)?;
    if occupied == 0 || occupied > n {
        return Err(Error::InvalidInput(
            "invalid occupied subspace extent".into(),
        ));
    }
    // split_at preserves the column stride for a single occupied orbital.
    // Both C and its transpose then satisfy the dense BLAS layout contract.
    let (c, _) = coefficients.split_at(Axis(1), occupied);
    let mut full = Array2::zeros((n, n));
    copy_physical_fock(fock, full.view_mut());
    // Rejection can skip later columns. Validate every active input first.
    if !full
        .iter()
        .chain(overlap.iter())
        .chain(c.iter())
        .all(|v| v.is_finite())
    {
        return Err(Error::Numerical(
            "nonfinite occupied stationarity input".into(),
        ));
    }

    let error = |e: algebra::Error| Error::Linalg(e.to_string());
    let mut sc = Array2::zeros((n, occupied));
    gemm_into(overlap, c, sc.view_mut()).map_err(error)?;
    let mut workspace = Array2::zeros((n + occupied, occupied.min(OCCUPIED_PANEL)));
    let mut maximum = 0.0_f64;
    let mut remaining = c;
    while remaining.ncols() != 0 {
        let width = remaining.ncols().min(OCCUPIED_PANEL);
        let (columns, rest) = remaining.split_at(Axis(1), width);
        remaining = rest;
        let (panel, _) = workspace.view_mut().split_at(Axis(1), width);
        let (mut residual, mut projected) = panel.split_at(Axis(0), n);

        // Project each FC panel onto the full occupied space.
        gemm_into(full.view(), columns, residual.view_mut()).map_err(error)?;
        gemm_into(c.t(), residual.view(), projected.view_mut()).map_err(error)?;
        gemm_update_into(sc.view(), projected.view(), residual.view_mut(), -1.0, 1.0)
            .map_err(error)?;
        for &value in &residual {
            if !value.is_finite() {
                return Err(Error::Numerical(
                    "nonfinite occupied stationarity residual".into(),
                ));
            }
            maximum = maximum.max(value.abs());
        }
        if maximum > limit {
            break;
        }
    }
    Ok(maximum)
}

/// Keep the two ndarray products in (FP)S order with the stored density.
/// The row-major Fock and both products share the layout of ndarray's dot.
/// Process spins in sequence so one workspace serves both channels.
pub(super) fn physical_commutator_max(
    focks: &[Array2<f64>],
    densities: &[Array2<f64>],
    overlap: ArrayView2<'_, f64>,
    nspin: usize,
) -> Result<f64> {
    let nspin = validate_channels(focks, densities, overlap, nspin)?;
    let n = overlap.nrows();
    let mut workspace = Array2::zeros((2 * n, n));
    let (mut full, mut fp) = workspace.view_mut().split_at(Axis(0), n);
    let mut maximum = 0.0_f64;
    for spin in 0..nspin {
        let fock = focks[spin].view();
        let density = densities[spin].view();
        validate_square_same_shape("orbital-gradient Fock", fock, n)?;
        validate_square_same_shape("orbital-gradient density", density, n)?;
        if !density.iter().all(|value| value.is_finite()) {
            return Err(Error::Numerical("nonfinite stationarity density".into()));
        }

        copy_physical_fock(fock, full.view_mut());
        general_mat_mul(1.0, &full, &density, 0.0, &mut fp);
        // FP is the last reader of F. Overwrite F with FPS.
        general_mat_mul(1.0, &fp, &overlap, 0.0, &mut full);
        for i in 0..n {
            // A nonfinite diagonal would give NaN in the full subtraction.
            if !full[[i, i]].is_finite() {
                return Err(Error::Numerical("nonfinite stationarity product".into()));
            }
            for j in 0..i {
                let residual = full[[i, j]] - full[[j, i]];
                if !residual.is_finite() {
                    return Err(Error::Numerical("nonfinite stationarity commutator".into()));
                }
                maximum = maximum.max(residual.abs());
            }
        }
    }
    Ok(maximum)
}

fn validate_channels(
    focks: &[Array2<f64>],
    densities: &[Array2<f64>],
    overlap: ArrayView2<'_, f64>,
    nspin: usize,
) -> Result<usize> {
    validate_square("orbital-gradient overlap", overlap)?;
    let nspin = nspin.max(1);
    if focks.len() < nspin || densities.len() < nspin {
        return Err(Error::InvalidInput(format!(
            "orbital-gradient stats need {nspin} spin channels, got focks={} densities={}",
            focks.len(),
            densities.len()
        )));
    }

    Ok(nspin)
}

pub(crate) fn spin_orbital_gradient_stats(
    focks: &[Array2<f64>],
    densities: &[Array2<f64>],
    overlap: ArrayView2<'_, f64>,
    nspin: usize,
) -> Result<OrbitalGradientStats> {
    let nspin = validate_channels(focks, densities, overlap, nspin)?;
    if nspin == 2 {
        let (ch0, ch1) = crate::parallel::join_pair(
            || {
                let g = commutator_orbital_gradient(focks[0].view(), densities[0].view(), overlap)?;
                Ok::<_, Error>(matrix_stats(g.view()))
            },
            || {
                let g = commutator_orbital_gradient(focks[1].view(), densities[1].view(), overlap)?;
                Ok::<_, Error>(matrix_stats(g.view()))
            },
        );
        let (s0, m0, c0) = ch0?;
        let (s1, m1, c1) = ch1?;
        return Ok(OrbitalGradientStats::from_parts(
            s0 + s1,
            m0.max(m1),
            c0 + c1,
        ));
    }

    let mut sum_squares = 0.0;
    let mut max_abs = 0.0;
    let mut count = 0usize;
    for ispin in 0..nspin {
        let gradient =
            commutator_orbital_gradient(focks[ispin].view(), densities[ispin].view(), overlap)?;
        let (channel_sum_squares, channel_max_abs, channel_count) = matrix_stats(gradient.view());
        sum_squares += channel_sum_squares;
        if channel_max_abs > max_abs {
            max_abs = channel_max_abs;
        }
        count += channel_count;
    }

    Ok(OrbitalGradientStats::from_parts(
        sum_squares,
        max_abs,
        count,
    ))
}

fn matrix_stats(matrix: ArrayView2<'_, f64>) -> (f64, f64, usize) {
    let mut sum_squares = 0.0;
    let mut max_abs = 0.0;
    for &value in matrix.iter() {
        let abs = value.abs();
        sum_squares += value * value;
        if abs > max_abs {
            max_abs = abs;
        }
    }
    (sum_squares, max_abs, matrix.len())
}

fn validate_square(name: &str, matrix: ArrayView2<'_, f64>) -> Result<()> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(format!(
            "{name} must be square, got {:?}",
            matrix.dim()
        )));
    }
    Ok(())
}

fn validate_square_same_shape(
    name: &str,
    matrix: ArrayView2<'_, f64>,
    expected: usize,
) -> Result<()> {
    validate_square(name, matrix)?;
    if matrix.nrows() != expected {
        return Err(Error::InvalidInput(format!(
            "{name} dimension {} does not match overlap dimension {expected}",
            matrix.nrows()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn identity2() -> Array2<f64> {
        array![[1.0, 0.0], [0.0, 1.0]]
    }

    fn stats_from_matrix(matrix: ArrayView2<'_, f64>) -> OrbitalGradientStats {
        let (sum_squares, max_abs, count) = matrix_stats(matrix);
        OrbitalGradientStats::from_parts(sum_squares, max_abs, count)
    }

    #[test]
    fn occupied_residual_matches_explicit_projection() {
        // The physical Fock excludes the unrelated lower triangle.
        let f = array![[1.0, 0.2, 0.1], [9.0, 2.0, -0.1], [8.0, 7.0, 3.0]];
        let s = array![[1.0, 0.0, 0.2], [0.0, 1.0, -0.1], [0.2, -0.1, 1.0]];
        let c = Array2::eye(3);
        let r = occupied_stationarity_max(f.view(), c.view(), s.view(), 2).unwrap();
        assert!((r - 0.08).abs() < 1e-14);

        // A single occupied vector nearly cancels its projection. Only an
        // active nonfinite coefficient may invalidate this residual.
        let f = array![[1.64, -0.48], [-0.48, 1.360000125]];
        let mut c = array![[0.6, f64::NAN], [0.8, f64::NAN]];
        let s = identity2();
        let col = array![[0.6_f64], [0.8]];
        let fc = f.dot(&col);
        let reference = &fc - &s.dot(&col).dot(&col.t().dot(&fc));
        let expected = reference.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let actual = occupied_stationarity_max(f.view(), c.view(), s.view(), 1).unwrap();
        assert!((actual - expected).abs() < 1e-14);
        c[[0, 0]] = f64::NAN;
        assert!(matches!(
            occupied_stationarity_max(f.view(), c.view(), s.view(), 1),
            Err(Error::Numerical(_))
        ));
    }

    #[test]
    fn occupied_panels_stop_only_after_a_strict_violation() {
        let last = OCCUPIED_PANEL;
        let occupied = last + 1;
        let n = occupied + 1;
        let mut f = Array2::zeros((n, n));
        let mut c = Array2::eye(n);
        let s = Array2::eye(n);
        // The coupling across panels must cancel in the occupied projection.
        f[[0, last]] = 1.0;
        f[[last, 0]] = f64::NAN;
        c[[0, occupied]] = f64::NAN;
        f[[0, occupied]] = 1e-6;
        f[[last, occupied]] = -2e-6;
        let check = |f: &Array2<f64>| {
            occupied_stationarity_max_until(f.view(), c.view(), s.view(), occupied, 1e-6)
        };
        assert_eq!(check(&f).unwrap(), 2e-6);
        f[[0, occupied]] = 1.5e-6;
        assert_eq!(check(&f).unwrap(), 1.5e-6);
        assert_eq!(
            occupied_stationarity_max(f.view(), c.view(), s.view(), occupied).unwrap(),
            2e-6
        );
        f[[last, occupied]] = f64::INFINITY;
        assert!(matches!(check(&f), Err(Error::Numerical(_))));
    }

    #[test]
    fn commutator_gradient_stats_cover_stationary_nonstationary_and_spin_channels() {
        {
            let fock = array![[1.0, 0.0], [0.0, 2.0]];
            let density = array![[2.0, 0.0], [0.0, 0.0]];
            let overlap = identity2();

            let gradient =
                commutator_orbital_gradient(fock.view(), density.view(), overlap.view()).unwrap();
            let stats = stats_from_matrix(gradient.view());

            assert!(stats.max_abs < 1.0e-14);
            assert!(stats.rms < 1.0e-14);
            assert!(stats.frobenius < 1.0e-14);
        }
        {
            let fock = array![[0.0, 1.0], [1.0, 0.0]];
            let density = array![[1.0, 0.0], [0.0, 0.0]];
            let overlap = identity2();

            let gradient =
                commutator_orbital_gradient(fock.view(), density.view(), overlap.view()).unwrap();
            let stats = stats_from_matrix(gradient.view());

            assert_eq!(gradient, array![[0.0, -1.0], [1.0, 0.0]]);
            assert!((stats.max_abs - 1.0).abs() < 1.0e-14);
            assert!((stats.rms - 0.5_f64.sqrt()).abs() < 1.0e-14);
            assert!((stats.frobenius - 2.0_f64.sqrt()).abs() < 1.0e-14);
        }
        {
            // Rounding the stored density can move the result across the gate.
            // The NaN in the unused lower triangle must have no effect.
            let focks = [array![[0.0, 5e-7], [f64::NAN, 0.0]]];
            let mut densities = [array![[2.0, 0.0], [0.0, 0.0]]];
            let overlap = identity2();
            let at_limit =
                physical_commutator_max(&focks, &densities, overlap.view(), 1).unwrap();
            assert_eq!(at_limit, 1e-6);
            densities[0][[0, 0]] = 2.0000000000000004;
            let above =
                physical_commutator_max(&focks, &densities, overlap.view(), 1).unwrap();
            assert!(above > 1e-6);
            densities[0][[1, 1]] = f64::NAN;
            assert!(matches!(
                physical_commutator_max(&focks, &densities, overlap.view(), 1),
                Err(Error::Numerical(_))
            ));
        }
        {
            // Each product entry is finite, but the pair difference overflows.
            let focks = [array![[f64::MAX, 0.0], [0.0, -f64::MAX]]];
            let densities = [Array2::ones((2, 2))];
            assert!(matches!(
                physical_commutator_max(&focks, &densities, identity2().view(), 1),
                Err(Error::Numerical(_))
            ));
            assert!(matches!(
                physical_commutator_max(
                    &[array![[f64::MAX]]],
                    &[array![[2.0]]],
                    array![[1.0]].view(),
                    1,
                ),
                Err(Error::Numerical(_))
            ));
        }
        {
            let overlap = identity2();
            let mut focks = vec![
                array![[0.0, 1.0], [1.0, 0.0]],
                array![[2.0, 0.0], [0.0, 3.0]],
            ];
            let mut densities = vec![
                array![[1.0, 0.0], [0.0, 0.0]],
                array![[0.0, 0.0], [0.0, 1.0]],
            ];

            let stats = spin_orbital_gradient_stats(&focks, &densities, overlap.view(), 2).unwrap();

            assert!((stats.max_abs - 1.0).abs() < 1.0e-14);
            assert!((stats.rms - 0.25_f64.sqrt()).abs() < 1.0e-14);
            assert!((stats.frobenius - 2.0_f64.sqrt()).abs() < 1.0e-14);

            // Both channels contribute. The second has full rank and the
            // larger maximum. An asymmetric S distinguishes the product order.
            focks[1] = array![[2.0, 4.0], [4.0, 3.0]];
            densities[1] = array![[1.0, 0.0], [0.0, 0.5]];
            let overlap = array![[1.0, 0.375], [0.25, 1.0]];
            let expected = spin_orbital_gradient_stats(&focks, &densities, overlap.view(), 2)
                .unwrap()
                .max_abs;
            let actual = physical_commutator_max(&focks, &densities, overlap.view(), 2).unwrap();
            assert_eq!(actual, expected);
            focks.reverse();
            densities.reverse();
            assert_eq!(
                physical_commutator_max(&focks, &densities, overlap.view(), 2).unwrap(),
                expected
            );
        }
    }
}
