use crate::error::{Error, Result};
use ndarray::{Array2, ArrayView2};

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

/// Restricted integer-occupation stationarity in occupied-factor form.
/// R=F C_o-S C_o(C_o^T F C_o) avoids the dense FPS-SPF products and never
/// subtracts two rounded density matrices. No occupied rank is truncated.
pub(crate) fn occupied_stationarity_max(
    fock: ArrayView2<'_, f64>,
    coefficients: ArrayView2<'_, f64>,
    overlap: ArrayView2<'_, f64>,
    occupied: usize,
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
    let c = coefficients.slice(ndarray::s![.., ..occupied]);
    let fc = fock.dot(&c);
    let sc = overlap.dot(&c);
    let projected = c.t().dot(&fc);
    let residual = fc - sc.dot(&projected);
    if !residual.iter().all(|value| value.is_finite()) {
        return Err(Error::Numerical(
            "nonfinite occupied stationarity residual".into(),
        ));
    }
    Ok(residual.iter().map(|value| value.abs()).fold(0.0, f64::max))
}

pub(crate) fn spin_orbital_gradient_stats(
    focks: &[Array2<f64>],
    densities: &[Array2<f64>],
    overlap: ArrayView2<'_, f64>,
    nspin: usize,
) -> Result<OrbitalGradientStats> {
    validate_square("orbital-gradient overlap", overlap)?;
    let nspin = nspin.max(1);
    if focks.len() < nspin || densities.len() < nspin {
        return Err(Error::InvalidInput(format!(
            "orbital-gradient stats need {nspin} spin channels, got focks={} densities={}",
            focks.len(),
            densities.len()
        )));
    }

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
            let overlap = identity2();
            let focks = vec![
                array![[0.0, 1.0], [1.0, 0.0]],
                array![[2.0, 0.0], [0.0, 3.0]],
            ];
            let densities = vec![
                array![[1.0, 0.0], [0.0, 0.0]],
                array![[0.0, 0.0], [0.0, 1.0]],
            ];

            let stats = spin_orbital_gradient_stats(&focks, &densities, overlap.view(), 2).unwrap();

            assert!((stats.max_abs - 1.0).abs() < 1.0e-14);
            assert!((stats.rms - 0.25_f64.sqrt()).abs() < 1.0e-14);
            assert!((stats.frobenius - 2.0_f64.sqrt()).abs() < 1.0e-14);
        }
    }
}
