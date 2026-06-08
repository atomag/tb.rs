use crate::{Error, Result};
use mctc::env::Real;
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Complex {
    pub re: Real,
    pub im: Real,
}

impl Complex {
    pub fn new(re: Real, im: Real) -> Self {
        Self { re, im }
    }

    pub fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }

    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    pub fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    pub fn scale(self, factor: Real) -> Self {
        Self {
            re: self.re * factor,
            im: self.im * factor,
        }
    }
}

pub(crate) fn accumulate_real_autocorrelation_fft(
    series: &[Real],
    lag_sums: &mut [Real],
    scratch: &mut Vec<Complex>,
) -> Result<()> {
    if series.is_empty() {
        return Err(Error::InvalidInput(
            "autocorrelation requires at least one sample".to_string(),
        ));
    }
    if lag_sums.len() < series.len() {
        return Err(Error::InvalidInput(format!(
            "autocorrelation output length {} is smaller than sample length {}",
            lag_sums.len(),
            series.len()
        )));
    }
    let padded_len = series
        .len()
        .checked_mul(2)
        .ok_or_else(|| Error::InvalidInput("autocorrelation series is too long".to_string()))?
        .next_power_of_two();
    scratch.clear();
    scratch.resize(padded_len, Complex::zero());
    for (value, &sample) in scratch.iter_mut().zip(series.iter()) {
        *value = Complex::new(sample, 0.0);
    }

    fft_1d(scratch, false);
    for value in scratch.iter_mut() {
        *value = value.mul(value.conj());
    }
    fft_1d(scratch, true);

    for (lag_sum, value) in lag_sums.iter_mut().zip(scratch.iter()).take(series.len()) {
        *lag_sum += value.re;
    }
    Ok(())
}

pub(crate) fn fft3(values: &mut [Complex], shape: [usize; 3], inverse: bool) -> Result<()> {
    let expected_len = checked_grid_len(shape, "FFT")?;
    if values.len() != expected_len {
        return Err(Error::InvalidInput(format!(
            "FFT value count {} does not match shape {:?} ({expected_len})",
            values.len(),
            shape
        )));
    }

    let [nx, ny, nz] = shape;
    let mut scratch = vec![Complex::zero(); nx.max(ny).max(nz)];

    for iy in 0..ny {
        for iz in 0..nz {
            for ix in 0..nx {
                scratch[ix] = values[grid_index(ix, iy, iz, shape)];
            }
            fft_1d(&mut scratch[..nx], inverse);
            for ix in 0..nx {
                values[grid_index(ix, iy, iz, shape)] = scratch[ix];
            }
        }
    }

    for ix in 0..nx {
        for iz in 0..nz {
            for iy in 0..ny {
                scratch[iy] = values[grid_index(ix, iy, iz, shape)];
            }
            fft_1d(&mut scratch[..ny], inverse);
            for iy in 0..ny {
                values[grid_index(ix, iy, iz, shape)] = scratch[iy];
            }
        }
    }

    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                scratch[iz] = values[grid_index(ix, iy, iz, shape)];
            }
            fft_1d(&mut scratch[..nz], inverse);
            for iz in 0..nz {
                values[grid_index(ix, iy, iz, shape)] = scratch[iz];
            }
        }
    }

    Ok(())
}

pub(crate) fn fft2_xy(values: &mut [Complex], shape: [usize; 3], inverse: bool) -> Result<()> {
    let expected_len = checked_grid_len(shape, "2D FFT")?;
    if values.len() != expected_len {
        return Err(Error::InvalidInput(format!(
            "2D FFT value count {} does not match shape {:?} ({expected_len})",
            values.len(),
            shape
        )));
    }
    let [nx, ny, nz] = shape;
    let mut scratch = vec![Complex::zero(); nx.max(ny)];

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                scratch[ix] = values[grid_index(ix, iy, iz, shape)];
            }
            fft_1d(&mut scratch[..nx], inverse);
            for ix in 0..nx {
                values[grid_index(ix, iy, iz, shape)] = scratch[ix];
            }
        }
    }

    for iz in 0..nz {
        for ix in 0..nx {
            for iy in 0..ny {
                scratch[iy] = values[grid_index(ix, iy, iz, shape)];
            }
            fft_1d(&mut scratch[..ny], inverse);
            for iy in 0..ny {
                values[grid_index(ix, iy, iz, shape)] = scratch[iy];
            }
        }
    }

    Ok(())
}

fn fft_1d(values: &mut [Complex], inverse: bool) {
    if values.len() <= 1 {
        return;
    }
    if values.len().is_power_of_two() {
        fft_radix2(values, inverse);
    } else {
        dft_1d(values, inverse);
    }
}

fn checked_grid_len(shape: [usize; 3], label: &str) -> Result<usize> {
    if shape.iter().any(|&dim| dim == 0) {
        return Err(Error::InvalidInput(format!(
            "{label} grid dimensions must be positive"
        )));
    }
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| Error::InvalidInput(format!("{label} grid shape {shape:?} is too large")))
}

fn fft_radix2(values: &mut [Complex], inverse: bool) {
    let n = values.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            values.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let angle = if inverse { 1.0 } else { -1.0 } * 2.0 * PI / len as Real;
        let root = Complex::new(angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let mut factor = Complex::new(1.0, 0.0);
            for offset in 0..(len / 2) {
                let even = values[start + offset];
                let odd = values[start + offset + len / 2].mul(factor);
                values[start + offset] = Complex::new(even.re + odd.re, even.im + odd.im);
                values[start + offset + len / 2] = Complex::new(even.re - odd.re, even.im - odd.im);
                factor = factor.mul(root);
            }
        }
        len <<= 1;
    }

    if inverse {
        let scale = 1.0 / n as Real;
        for value in values {
            *value = value.scale(scale);
        }
    }
}

fn dft_1d(values: &mut [Complex], inverse: bool) {
    let n = values.len();
    let input = values.to_vec();
    let sign = if inverse { 1.0 } else { -1.0 };
    for (k, output) in values.iter_mut().enumerate() {
        let mut sum = Complex::zero();
        for (j, &sample) in input.iter().enumerate() {
            let angle = sign * 2.0 * PI * (j * k) as Real / n as Real;
            let phase = Complex::new(angle.cos(), angle.sin());
            let term = sample.mul(phase);
            sum.re += term.re;
            sum.im += term.im;
        }
        if inverse {
            sum = sum.scale(1.0 / n as Real);
        }
        *output = sum;
    }
}

fn grid_index(ix: usize, iy: usize, iz: usize, shape: [usize; 3]) -> usize {
    (ix * shape[1] + iy) * shape[2] + iz
}
