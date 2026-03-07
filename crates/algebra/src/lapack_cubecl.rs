use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::{Error, Real, Result};
use cubecl::client::ComputeClient;
use cubecl::frontend::CubePrimitive;
use cubecl::ir::{features::TypeUsage, ElemType, FloatKind};
use cubecl::Runtime;
use ndarray::{Array1, Array2};

#[cfg(all(
    feature = "cubecl-runtime-cpu",
    any(feature = "cubecl-runtime-cuda", feature = "cubecl-runtime-wgpu")
))]
compile_error!(
    "select exactly one CubeCL runtime feature for algebra: cubecl-runtime-cpu, cubecl-runtime-cuda, or cubecl-runtime-wgpu"
);
#[cfg(all(feature = "cubecl-runtime-cuda", feature = "cubecl-runtime-wgpu"))]
compile_error!(
    "select exactly one CubeCL runtime feature for algebra: cubecl-runtime-cpu, cubecl-runtime-cuda, or cubecl-runtime-wgpu"
);
#[cfg(not(any(
    feature = "cubecl-runtime-cpu",
    feature = "cubecl-runtime-cuda",
    feature = "cubecl-runtime-wgpu"
)))]
compile_error!(
    "algebra requires one CubeCL runtime feature: cubecl-runtime-cpu, cubecl-runtime-cuda, or cubecl-runtime-wgpu"
);

#[cfg(feature = "cubecl-runtime-cpu")]
type ActiveRuntime = cubecl_cpu::CpuRuntime;
#[cfg(feature = "cubecl-runtime-cpu")]
type ActiveDevice = cubecl_cpu::CpuDevice;
#[cfg(feature = "cubecl-runtime-cuda")]
type ActiveRuntime = cubecl_cuda::CudaRuntime;
#[cfg(feature = "cubecl-runtime-cuda")]
type ActiveDevice = cubecl_cuda::CudaDevice;
#[cfg(feature = "cubecl-runtime-wgpu")]
type ActiveRuntime = cubecl_wgpu::WgpuRuntime;
#[cfg(feature = "cubecl-runtime-wgpu")]
type ActiveDevice = cubecl_wgpu::WgpuDevice;

const MAX_BISECTION_ITERATIONS: usize = 256;
const MAX_INVERSE_ITERATIONS: usize = 12;
const REORTHOGONALIZATION_PASSES: usize = 2;

pub(crate) struct SymmetricEigenOutput {
    pub(crate) eigenvalues: Array1<Real>,
    pub(crate) eigenvectors: Array2<Real>,
    pub(crate) isuppz: Vec<i32>,
}

fn default_client() -> Result<ComputeClient<ActiveRuntime>> {
    let init = catch_unwind(AssertUnwindSafe(|| {
        let device = default_device();
        ActiveRuntime::client(&device)
    }));
    init.map_err(|_| {
        Error::Numerical("cubecl symmetric eigensolver failed to initialize runtime".to_string())
    })
}

fn default_device() -> ActiveDevice {
    #[cfg(feature = "cubecl-runtime-cpu")]
    {
        ActiveDevice::default()
    }
    #[cfg(feature = "cubecl-runtime-cuda")]
    {
        ActiveDevice::new(0)
    }
    #[cfg(feature = "cubecl-runtime-wgpu")]
    {
        ActiveDevice::DefaultDevice
    }
}

fn ensure_f64_support(client: &ComputeClient<ActiveRuntime>) -> Result<()> {
    if client
        .properties()
        .supports_type(ElemType::Float(FloatKind::F64))
        && f64::supported_uses(client).contains(TypeUsage::Arithmetic)
    {
        Ok(())
    } else {
        Err(Error::Numerical(
            "selected CubeCL runtime does not support f64 arithmetic for the LAPACK eigensolver"
                .to_string(),
        ))
    }
}

fn safe_divisor(value: Real, pivmin: Real) -> Real {
    if value.abs() < pivmin {
        if value < 0.0 {
            -pivmin
        } else {
            pivmin
        }
    } else {
        value
    }
}

fn dense_one_norm(matrix: &Array2<Real>) -> Real {
    let mut max_sum: Real = 0.0;
    for col in 0..matrix.ncols() {
        let mut col_sum = 0.0;
        for row in 0..matrix.nrows() {
            col_sum += matrix[[row, col]].abs();
        }
        max_sum = max_sum.max(col_sum);
    }
    max_sum
}

fn tridiagonal_one_norm(diag: &[Real], offdiag: &[Real]) -> Real {
    let n = diag.len();
    let mut max_sum: Real = 0.0;
    for i in 0..n {
        let mut col_sum = diag[i].abs();
        if i > 0 {
            col_sum += offdiag[i - 1].abs();
        }
        if i + 1 < n {
            col_sum += offdiag[i].abs();
        }
        max_sum = max_sum.max(col_sum);
    }
    max_sum
}

fn householder_tridiagonalize(matrix: &Array2<Real>) -> (Vec<Real>, Vec<Real>, Array2<Real>) {
    let n = matrix.nrows();
    let mut orthogonal = matrix.to_owned();
    let mut diag = vec![0.0; n];
    let mut offdiag = vec![0.0; n];

    if n == 0 {
        return (diag, offdiag, orthogonal);
    }

    for col in 0..n {
        diag[col] = orthogonal[[n - 1, col]];
    }

    for i_rev in 1..n {
        let i = n - i_rev;
        let mut scale = 0.0;
        let mut h = 0.0;
        for value in diag.iter().take(i) {
            scale += value.abs();
        }

        if scale == 0.0 {
            offdiag[i] = diag[i - 1];
            for j in 0..i {
                diag[j] = orthogonal[[i - 1, j]];
                orthogonal[[i, j]] = 0.0;
                orthogonal[[j, i]] = 0.0;
            }
        } else {
            for value in diag.iter_mut().take(i) {
                *value /= scale;
                h += *value * *value;
            }

            let f = diag[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            offdiag[i] = scale * g;
            h -= f * g;
            diag[i - 1] = f - g;

            for value in offdiag.iter_mut().take(i) {
                *value = 0.0;
            }

            for j in 0..i {
                let fj = diag[j];
                orthogonal[[j, i]] = fj;
                let mut gj = offdiag[j] + orthogonal[[j, j]] * fj;
                for k in (j + 1)..i {
                    gj += orthogonal[[k, j]] * diag[k];
                    offdiag[k] += orthogonal[[k, j]] * fj;
                }
                offdiag[j] = gj;
            }

            let mut fsum = 0.0;
            for j in 0..i {
                offdiag[j] /= h;
                fsum += offdiag[j] * diag[j];
            }
            let hh = fsum / (h + h);
            for j in 0..i {
                offdiag[j] -= hh * diag[j];
            }

            for j in 0..i {
                let fj = diag[j];
                let gj = offdiag[j];
                for k in j..i {
                    orthogonal[[k, j]] -= fj * offdiag[k] + gj * diag[k];
                }
                diag[j] = orthogonal[[i - 1, j]];
                orthogonal[[i, j]] = 0.0;
            }
        }

        diag[i] = h;
    }

    if n > 1 {
        for i in 0..(n - 1) {
            orthogonal[[n - 1, i]] = orthogonal[[i, i]];
            orthogonal[[i, i]] = 1.0;
            let h = diag[i + 1];
            if h != 0.0 {
                for k in 0..=i {
                    diag[k] = orthogonal[[k, i + 1]] / h;
                }
                for j in 0..=i {
                    let mut g = 0.0;
                    for k in 0..=i {
                        g += orthogonal[[k, i + 1]] * orthogonal[[k, j]];
                    }
                    for k in 0..=i {
                        orthogonal[[k, j]] -= g * diag[k];
                    }
                }
            }
            for k in 0..=i {
                orthogonal[[k, i + 1]] = 0.0;
            }
        }
    }

    for j in 0..n {
        diag[j] = orthogonal[[n - 1, j]];
        orthogonal[[n - 1, j]] = 0.0;
    }
    orthogonal[[n - 1, n - 1]] = 1.0;
    offdiag[0] = 0.0;

    for i in 1..n {
        offdiag[i - 1] = offdiag[i];
    }
    offdiag[n - 1] = 0.0;

    (diag, offdiag, orthogonal)
}

fn tridiagonal_matvec(diag: &[Real], offdiag: &[Real], vector: &[Real]) -> Vec<Real> {
    let n = diag.len();
    let mut out = vec![0.0; n];
    for i in 0..n {
        out[i] += diag[i] * vector[i];
        if i > 0 {
            out[i] += offdiag[i - 1] * vector[i - 1];
        }
        if i + 1 < n {
            out[i] += offdiag[i] * vector[i + 1];
        }
    }
    out
}

fn vector_norm(vector: &[Real]) -> Real {
    vector
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn normalize_vector(vector: &mut [Real]) -> bool {
    let norm = vector_norm(vector);
    if !norm.is_finite() || norm <= f64::MIN_POSITIVE {
        return false;
    }
    for value in vector {
        *value /= norm;
    }
    true
}

fn orthogonalize_against(previous: &Array2<Real>, upto: usize, vector: &mut [Real]) {
    for _ in 0..REORTHOGONALIZATION_PASSES {
        for col in 0..upto {
            let mut dot = 0.0;
            for row in 0..vector.len() {
                dot += previous[[row, col]] * vector[row];
            }
            for row in 0..vector.len() {
                vector[row] -= dot * previous[[row, col]];
            }
        }
    }
}

fn tridiagonal_support_intervals(vectors: &Array2<Real>, abstol: Real) -> Vec<i32> {
    let n = vectors.nrows();
    let mut isuppz = vec![0; 2 * vectors.ncols()];
    let base_tol = (abstol.abs() + f64::EPSILON).sqrt() * 16.0;
    for col in 0..vectors.ncols() {
        let mut max_abs: Real = 0.0;
        for row in 0..n {
            max_abs = max_abs.max(vectors[[row, col]].abs());
        }
        let tol = (max_abs * base_tol).max(128.0 * f64::EPSILON);
        let mut first = 0usize;
        let mut last = n.saturating_sub(1);
        let mut found = false;
        for row in 0..n {
            if vectors[[row, col]].abs() > tol {
                first = row;
                found = true;
                break;
            }
        }
        if found {
            for row_rev in 0..n {
                let row = n - 1 - row_rev;
                if vectors[[row, col]].abs() > tol {
                    last = row;
                    break;
                }
            }
        }
        isuppz[2 * col] = (first + 1) as i32;
        isuppz[2 * col + 1] = (last + 1) as i32;
    }
    isuppz
}

fn spectral_bounds(diag: &[Real], offdiag: &[Real]) -> (Real, Real) {
    let n = diag.len();
    let mut lower = diag[0];
    let mut upper = diag[0];
    for i in 0..n {
        let radius = if n == 1 {
            0.0
        } else if i == 0 {
            offdiag[0].abs()
        } else if i + 1 == n {
            offdiag[i - 1].abs()
        } else {
            offdiag[i - 1].abs() + offdiag[i].abs()
        };
        lower = lower.min(diag[i] - radius);
        upper = upper.max(diag[i] + radius);
    }
    if lower == upper {
        let delta = (upper.abs() + 1.0) * f64::EPSILON.sqrt();
        (lower - delta, upper + delta)
    } else {
        (lower, upper)
    }
}

fn pivmin(diag: &[Real], offdiag: &[Real]) -> Real {
    let norm = tridiagonal_one_norm(diag, offdiag).max(1.0);
    (f64::MIN_POSITIVE * norm).max(f64::MIN_POSITIVE)
}

fn sturm_count(diag: &[Real], offdiag: &[Real], x: Real, pivmin: Real) -> usize {
    let n = diag.len();
    if n == 0 {
        return 0;
    }

    let mut count = 0usize;
    let mut q = safe_divisor(diag[0] - x, pivmin);
    if q <= 0.0 {
        count += 1;
    }
    for i in 1..n {
        q = safe_divisor(diag[i] - x - (offdiag[i - 1] * offdiag[i - 1]) / q, pivmin);
        if q <= 0.0 {
            count += 1;
        }
    }
    count
}

fn eigenvalue_tolerance(left: Real, right: Real, abstol: Real, pivmin: Real) -> Real {
    abstol
        .abs()
        .max(2.0 * f64::EPSILON * left.abs().max(right.abs()).max(1.0))
        .max(4.0 * pivmin)
}

fn bisect_kth_eigenvalue(
    diag: &[Real],
    offdiag: &[Real],
    k: usize,
    lower: Real,
    upper: Real,
    abstol: Real,
    pivmin: Real,
) -> Real {
    let mut left = lower;
    let mut right = upper;
    for _ in 0..MAX_BISECTION_ITERATIONS {
        let mid = 0.5 * (left + right);
        let count = sturm_count(diag, offdiag, mid, pivmin);
        if count <= k {
            left = mid;
        } else {
            right = mid;
        }
        if (right - left).abs() <= eigenvalue_tolerance(left, right, abstol, pivmin) {
            break;
        }
    }
    0.5 * (left + right)
}

fn bisect_all_eigenvalues(diag: &[Real], offdiag: &[Real], abstol: Real) -> Vec<Real> {
    let n = diag.len();
    if n == 0 {
        return Vec::new();
    }
    let (lower, upper) = spectral_bounds(diag, offdiag);
    let pivmin = pivmin(diag, offdiag);
    (0..n)
        .map(|k| bisect_kth_eigenvalue(diag, offdiag, k, lower, upper, abstol, pivmin))
        .collect()
}

fn solve_shifted_tridiagonal(
    diag: &[Real],
    offdiag: &[Real],
    shift: Real,
    rhs: &[Real],
    pivmin: Real,
) -> Vec<Real> {
    let n = diag.len();
    let mut cprime = vec![0.0; n.saturating_sub(1)];
    let mut dprime = vec![0.0; n];

    let mut denom = safe_divisor(diag[0] - shift, pivmin);
    if n > 1 {
        cprime[0] = offdiag[0] / denom;
    }
    dprime[0] = rhs[0] / denom;

    for i in 1..n {
        denom = safe_divisor(diag[i] - shift - offdiag[i - 1] * cprime[i - 1], pivmin);
        if i + 1 < n {
            cprime[i] = offdiag[i] / denom;
        }
        dprime[i] = (rhs[i] - offdiag[i - 1] * dprime[i - 1]) / denom;
    }

    let mut solution = vec![0.0; n];
    solution[n - 1] = dprime[n - 1];
    for i_rev in 0..(n - 1) {
        let i = n - 2 - i_rev;
        solution[i] = dprime[i] - cprime[i] * solution[i + 1];
    }
    solution
}

fn residual_norm(diag: &[Real], offdiag: &[Real], eigenvalue: Real, vector: &[Real]) -> Real {
    let applied = tridiagonal_matvec(diag, offdiag, vector);
    let mut residual = vec![0.0; vector.len()];
    for i in 0..vector.len() {
        residual[i] = applied[i] - eigenvalue * vector[i];
    }
    vector_norm(&residual)
}

fn initial_vector(n: usize, index: usize, salt: usize) -> Vec<Real> {
    let mut vector = vec![0.0; n];
    vector[index % n] = 1.0;
    if n > 1 {
        vector[(index + salt + 1) % n] = 0.5;
    }
    for (row, value) in vector.iter_mut().enumerate() {
        *value += (((row + 1) * (index + salt + 1)) % 7) as Real * 1.0e-3;
    }
    let _ = normalize_vector(&mut vector);
    vector
}

fn inverse_iteration_eigenvectors(
    diag: &[Real],
    offdiag: &[Real],
    eigenvalues: &[Real],
    abstol: Real,
) -> Result<(Array2<Real>, Vec<i32>)> {
    let n = diag.len();
    let mut vectors = Array2::zeros((n, n));
    if n == 0 {
        return Ok((vectors, Vec::new()));
    }

    let pivmin = pivmin(diag, offdiag);
    let norm = tridiagonal_one_norm(diag, offdiag).max(1.0);
    let residual_tol = abstol
        .abs()
        .max(64.0 * f64::EPSILON * norm)
        .max(8.0 * pivmin);
    let cluster_tol = abstol
        .abs()
        .max(128.0 * f64::EPSILON * norm)
        .max(16.0 * pivmin);

    for (idx, &eigenvalue) in eigenvalues.iter().enumerate() {
        let mut vector = initial_vector(n, idx, 0);
        let mut converged = false;
        for iter in 0..MAX_INVERSE_ITERATIONS {
            let perturb = if iter == 0 {
                0.0
            } else {
                let scale = (iter.div_ceil(2) as Real) * cluster_tol;
                if iter % 2 == 0 {
                    -scale
                } else {
                    scale
                }
            };
            let shift = eigenvalue + perturb;
            let mut candidate = solve_shifted_tridiagonal(diag, offdiag, shift, &vector, pivmin);
            orthogonalize_against(&vectors, idx, &mut candidate);
            if !normalize_vector(&mut candidate) {
                vector = initial_vector(n, idx, iter + 1);
                continue;
            }
            let resid = residual_norm(diag, offdiag, eigenvalue, &candidate);
            vector = candidate;
            if resid <= residual_tol {
                converged = true;
                break;
            }
        }

        orthogonalize_against(&vectors, idx, &mut vector);
        if !normalize_vector(&mut vector) {
            return Err(Error::Numerical(format!(
                "CubeCL symmetric eigensolver failed to construct eigenvector {}",
                idx
            )));
        }

        let final_residual = residual_norm(diag, offdiag, eigenvalue, &vector);
        if !converged && final_residual > 32.0 * residual_tol {
            return Err(Error::Numerical(
                "CubeCL symmetric eigensolver inverse iteration did not converge".to_string(),
            ));
        }

        for row in 0..n {
            vectors[[row, idx]] = vector[row];
        }
    }

    let isuppz = tridiagonal_support_intervals(&vectors, abstol);
    Ok((vectors, isuppz))
}

fn apply_orthogonal_basis(
    orthogonal: &Array2<Real>,
    tridiagonal_vectors: &Array2<Real>,
) -> Array2<Real> {
    orthogonal.dot(tridiagonal_vectors)
}

pub(crate) struct SymmetricEigenRuntime {
    _client: ComputeClient<ActiveRuntime>,
}

impl SymmetricEigenRuntime {
    pub(crate) fn new() -> Result<Self> {
        let client = default_client()?;
        ensure_f64_support(&client)?;
        Ok(Self { _client: client })
    }

    pub(crate) fn symmetric_eigensystem(
        &self,
        matrix: &Array2<Real>,
        compute_vectors: bool,
        abstol: Real,
    ) -> Result<SymmetricEigenOutput> {
        if matrix.nrows() != matrix.ncols() {
            return Err(Error::InvalidInput(
                "eigenvalues_eigenvectors: matrix must be square".to_string(),
            ));
        }

        let n = matrix.nrows();
        if n == 0 {
            return Ok(SymmetricEigenOutput {
                eigenvalues: Array1::zeros(0),
                eigenvectors: Array2::zeros((0, 0)),
                isuppz: Vec::new(),
            });
        }
        if n == 1 {
            let mut vectors = Array2::zeros((1, if compute_vectors { 1 } else { 0 }));
            if compute_vectors {
                vectors[[0, 0]] = 1.0;
            }
            let isuppz = if compute_vectors {
                vec![1, 1]
            } else {
                Vec::new()
            };
            return Ok(SymmetricEigenOutput {
                eigenvalues: Array1::from_vec(vec![matrix[[0, 0]]]),
                eigenvectors: vectors,
                isuppz,
            });
        }

        let dense_norm = dense_one_norm(matrix).max(1.0);
        let abstol = abstol.abs().max(64.0 * f64::EPSILON * dense_norm);

        let (diag, offdiag, orthogonal) = householder_tridiagonalize(matrix);
        let eigenvalues = Array1::from_vec(bisect_all_eigenvalues(&diag, &offdiag, abstol));

        let (eigenvectors, isuppz) = if compute_vectors {
            let (tridiagonal_vectors, _tridiagonal_support) = inverse_iteration_eigenvectors(
                &diag,
                &offdiag,
                eigenvalues.as_slice().unwrap(),
                abstol,
            )?;
            let eigenvectors = apply_orthogonal_basis(&orthogonal, &tridiagonal_vectors);
            let isuppz = tridiagonal_support_intervals(&eigenvectors, abstol);
            (eigenvectors, isuppz)
        } else {
            (Array2::zeros((n, 0)), Vec::new())
        };

        if eigenvalues.iter().any(|value| !value.is_finite())
            || eigenvectors.iter().any(|value| !value.is_finite())
        {
            return Err(Error::Numerical(
                "CubeCL symmetric eigensolver produced non-finite values".to_string(),
            ));
        }

        Ok(SymmetricEigenOutput {
            eigenvalues,
            eigenvectors,
            isuppz,
        })
    }
}

#[cfg(test)]
fn reconstruct_from_tridiagonal(diag: &[Real], offdiag: &[Real]) -> Array2<Real> {
    let n = diag.len();
    let mut out = Array2::zeros((n, n));
    for i in 0..n {
        out[[i, i]] = diag[i];
        if i + 1 < n {
            out[[i, i + 1]] = offdiag[i];
            out[[i + 1, i]] = offdiag[i];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_householder_tridiagonalize_reconstructs_input() {
        let matrix = array![[3.0, 0.5, -0.1], [0.5, 4.0, 0.25], [-0.1, 0.25, 5.0]];
        let (diag, offdiag, q) = householder_tridiagonalize(&matrix);
        let tri = reconstruct_from_tridiagonal(&diag, &offdiag);
        let reconstructed = q.dot(&tri).dot(&q.t().to_owned());

        for i in 0..matrix.nrows() {
            for j in 0..matrix.ncols() {
                assert!(
                    (reconstructed[[i, j]] - matrix[[i, j]]).abs() < 1e-10,
                    "mismatch at ({i},{j}): {} vs {}",
                    reconstructed[[i, j]],
                    matrix[[i, j]]
                );
            }
        }
    }

    #[test]
    fn test_host_eigensolver_handles_diagonal_matrix() {
        let runtime = SymmetricEigenRuntime::new().unwrap();
        let matrix = array![[2.0, 0.0], [0.0, 5.0]];
        let solved = runtime.symmetric_eigensystem(&matrix, true, 0.0).unwrap();

        assert!((solved.eigenvalues[0] - 2.0).abs() < 1e-12);
        assert!((solved.eigenvalues[1] - 5.0).abs() < 1e-12);
        let identity = solved.eigenvectors.t().dot(&solved.eigenvectors);
        assert!((identity[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((identity[[1, 1]] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_host_eigensolver_handles_dense_symmetric_matrix() {
        let runtime = SymmetricEigenRuntime::new().unwrap();
        let matrix = array![[3.0, 0.25], [0.25, 4.0]];
        let solved = runtime.symmetric_eigensystem(&matrix, true, 0.0).unwrap();
        let reconstructed = solved
            .eigenvectors
            .dot(&Array2::from_diag(&solved.eigenvalues))
            .dot(&solved.eigenvectors.t().to_owned());

        for row in 0..2 {
            for col in 0..2 {
                assert!((reconstructed[[row, col]] - matrix[[row, col]]).abs() < 1e-10);
            }
        }
    }
}
