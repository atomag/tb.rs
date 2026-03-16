use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::{Error, Real, Result};
use cubecl::client::ComputeClient;
use cubecl::frontend::CubePrimitive;
use cubecl::ir::{features::TypeUsage, ElemType, FloatKind};
use cubecl::Runtime;
use ndarray::{Array1, Array2};

use super::dstemr::{dstemr, DstemrJobz, DstemrRange};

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

const MAX_QL_ITERATIONS: usize = 128;
const REORTHOGONALIZATION_PASSES: usize = 2;

#[allow(dead_code)]
pub(crate) struct SymmetricEigenOutput {
    pub(crate) eigenvalues: Array1<Real>,
    pub(crate) eigenvectors: Array2<Real>,
    pub(crate) isuppz: Vec<i32>,
    pub(crate) work_matrix: Array2<Real>,
}

pub(crate) struct TridiagonalEigenOutput {
    pub(crate) eigenvalues: Array1<Real>,
    pub(crate) eigenvectors: Array2<Real>,
    pub(crate) isuppz: Vec<i32>,
    pub(crate) work_matrix: Array2<Real>,
}

#[derive(Default)]
struct EigenSortScratch {
    order: Vec<usize>,
    perm: Vec<usize>,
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

#[allow(dead_code)]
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

fn dot_columns(vectors: &Array2<Real>, lhs: usize, rhs: usize) -> Real {
    let mut dot = 0.0;
    for row in 0..vectors.nrows() {
        dot += vectors[[row, lhs]] * vectors[[row, rhs]];
    }
    dot
}

fn normalize_column(vectors: &mut Array2<Real>, col: usize) -> bool {
    let mut norm = 0.0;
    for row in 0..vectors.nrows() {
        let value = vectors[[row, col]];
        norm += value * value;
    }
    norm = norm.sqrt();
    if !norm.is_finite() || norm <= f64::MIN_POSITIVE {
        return false;
    }
    for row in 0..vectors.nrows() {
        vectors[[row, col]] /= norm;
    }
    true
}

fn reorthonormalize_columns(vectors: &mut Array2<Real>) -> bool {
    for col in 0..vectors.ncols() {
        for _ in 0..REORTHOGONALIZATION_PASSES {
            for prev in 0..col {
                let dot = dot_columns(vectors, prev, col);
                for row in 0..vectors.nrows() {
                    vectors[[row, col]] -= dot * vectors[[row, prev]];
                }
            }
        }
        if !normalize_column(vectors, col) {
            return false;
        }
    }
    true
}

#[allow(dead_code)]
fn rayleigh_quotient(matrix: &Array2<Real>, vectors: &Array2<Real>, col: usize) -> Real {
    let mut quotient = 0.0;
    for row in 0..matrix.nrows() {
        let mut applied = 0.0;
        for inner in 0..matrix.ncols() {
            applied += matrix[[row, inner]] * vectors[[inner, col]];
        }
        quotient += vectors[[row, col]] * applied;
    }
    quotient
}

#[allow(dead_code)]
fn refine_eigenpairs(
    matrix: &Array2<Real>,
    eigenvalues: &mut Array1<Real>,
    eigenvectors: &mut Array2<Real>,
) -> Result<()> {
    if eigenvectors.ncols() == 0 {
        return Ok(());
    }
    if !reorthonormalize_columns(eigenvectors) {
        return Err(Error::Numerical(
            "CubeCL symmetric eigensolver failed to reorthonormalize eigenvectors".to_string(),
        ));
    }

    let mut order = (0..eigenvectors.ncols())
        .map(|col| (rayleigh_quotient(matrix, eigenvectors, col), col))
        .collect::<Vec<_>>();
    order.sort_by(|(lhs, _), (rhs, _)| lhs.total_cmp(rhs));

    let mut refined_values = Array1::zeros(eigenvalues.len());
    let mut refined_vectors = Array2::zeros(eigenvectors.raw_dim());
    for (new_col, (value, old_col)) in order.iter().copied().enumerate() {
        refined_values[new_col] = value;
        for row in 0..eigenvectors.nrows() {
            refined_vectors[[row, new_col]] = eigenvectors[[row, old_col]];
        }
    }

    *eigenvalues = refined_values;
    *eigenvectors = refined_vectors;
    Ok(())
}

fn sort_eigenpairs_by_value(
    eigenvalues: &mut Array1<Real>,
    eigenvectors: &mut Array2<Real>,
    mut isuppz: Option<&mut [i32]>,
    scratch: &mut EigenSortScratch,
) {
    let n = eigenvalues.len();
    if n <= 1 {
        return;
    }

    scratch.order.clear();
    scratch.order.extend(0..n);
    scratch
        .order
        .sort_by(|&lhs, &rhs| eigenvalues[lhs].total_cmp(&eigenvalues[rhs]));

    scratch.perm.resize(n, 0);
    for (new_idx, &old_idx) in scratch.order.iter().enumerate() {
        scratch.perm[old_idx] = new_idx;
    }

    for i in 0..n {
        while scratch.perm[i] != i {
            let j = scratch.perm[i];
            if let Some(values) = eigenvalues.as_slice_mut() {
                values.swap(i, j);
            } else {
                let tmp = eigenvalues[i];
                eigenvalues[i] = eigenvalues[j];
                eigenvalues[j] = tmp;
            }
            if eigenvectors.ncols() > 0 {
                for row in 0..eigenvectors.nrows() {
                    let tmp = eigenvectors[[row, i]];
                    eigenvectors[[row, i]] = eigenvectors[[row, j]];
                    eigenvectors[[row, j]] = tmp;
                }
            }
            if let Some(supports) = isuppz.as_deref_mut() {
                if 2 * j + 1 < supports.len() {
                    supports.swap(2 * i, 2 * j);
                    supports.swap(2 * i + 1, 2 * j + 1);
                }
            }
            scratch.perm.swap(i, j);
        }
    }
}

#[allow(dead_code)]
fn symmetric_copy(matrix: &Array2<Real>) -> Array2<Real> {
    let n = matrix.nrows();
    let mut out = matrix.to_owned();
    for j in 0..n {
        for i in (j + 1)..n {
            let value = 0.5 * (out[[i, j]] + out[[j, i]]);
            out[[i, j]] = value;
            out[[j, i]] = value;
        }
    }
    out
}

#[allow(dead_code)]
fn householder_tridiagonalize(
    matrix: &Array2<Real>,
) -> Result<(Vec<Real>, Vec<Real>, Array2<Real>)> {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(Error::InvalidInput(
            "eigenvalues_eigenvectors: matrix must be square".to_string(),
        ));
    }

    let mut q = symmetric_copy(matrix);
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    if n == 0 {
        return Ok((d, e, q));
    }

    for i_rev in 1..n {
        let i = n - i_rev;
        let l = i - 1;
        let mut scale = 0.0;
        let mut h = 0.0;

        if l > 0 {
            for k in 0..=l {
                scale += q[[i, k]].abs();
            }
            if scale <= f64::MIN_POSITIVE {
                e[i] = q[[i, l]];
            } else {
                for k in 0..=l {
                    q[[i, k]] /= scale;
                    h += q[[i, k]] * q[[i, k]];
                }
                let f = q[[i, l]];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                q[[i, l]] = f - g;

                let mut acc = 0.0;
                for j in 0..=l {
                    q[[j, i]] = q[[i, j]] / h;
                    let mut g_j = 0.0;
                    for k in 0..=j {
                        g_j += q[[j, k]] * q[[i, k]];
                    }
                    for k in (j + 1)..=l {
                        g_j += q[[k, j]] * q[[i, k]];
                    }
                    e[j] = g_j / h;
                    acc += e[j] * q[[i, j]];
                }

                let hh = acc / (h + h);
                for j in 0..=l {
                    let f_j = q[[i, j]];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        q[[j, k]] -= f_j * e[k] + g_j * q[[i, k]];
                    }
                }
            }
        } else {
            e[i] = q[[i, l]];
        }

        d[i] = h;
    }

    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n {
        if i > 0 && d[i].abs() > f64::MIN_POSITIVE {
            let l = i - 1;
            for j in 0..=l {
                let mut g = 0.0;
                for k in 0..=l {
                    g += q[[i, k]] * q[[k, j]];
                }
                for k in 0..=l {
                    q[[k, j]] -= g * q[[k, i]];
                }
            }
        }
        d[i] = q[[i, i]];
        q[[i, i]] = 1.0;
        for j in 0..i {
            q[[j, i]] = 0.0;
            q[[i, j]] = 0.0;
        }
    }

    Ok((d, e, q))
}

fn tridiagonal_work_matrix(diagonal: &[Real], off_diagonal: &[Real]) -> Array2<Real> {
    let n = diagonal.len();
    let mut out = Array2::zeros((n, n));
    for i in 0..n {
        out[[i, i]] = diagonal[i];
        if i > 0 {
            let value = off_diagonal[i];
            out[[i - 1, i]] = value;
            out[[i, i - 1]] = value;
        }
    }
    out
}

fn implicit_ql(
    diagonal: &mut [Real],
    off_diagonal: &mut [Real],
    eigenvectors: &mut Array2<Real>,
) -> Result<()> {
    let n = diagonal.len();
    if n == 0 {
        return Ok(());
    }

    for i in 1..n {
        off_diagonal[i - 1] = off_diagonal[i];
    }
    off_diagonal[n - 1] = 0.0;

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let test = diagonal[m].abs() + diagonal[m + 1].abs();
                if off_diagonal[m].abs() + test == test {
                    break;
                }
                m += 1;
            }

            if m == l {
                break;
            }
            if iter >= MAX_QL_ITERATIONS {
                return Err(Error::Numerical(
                    "CubeCL symmetric eigensolver failed to converge in implicit QL".to_string(),
                ));
            }
            iter += 1;

            let mut g = (diagonal[l + 1] - diagonal[l]) / (2.0 * off_diagonal[l]);
            let mut r = (g * g + 1.0).sqrt();
            g = diagonal[m] - diagonal[l] + off_diagonal[l] / (g + r.copysign(g));
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;

            for i_rev in l..m {
                let i = m - 1 - (i_rev - l);
                let f = s * off_diagonal[i];
                let b = c * off_diagonal[i];
                if f.abs() >= g.abs() {
                    c = g / f;
                    r = (c * c + 1.0).sqrt();
                    off_diagonal[i + 1] = f * r;
                    s = 1.0 / r;
                    c *= s;
                } else {
                    s = f / g;
                    r = (s * s + 1.0).sqrt();
                    off_diagonal[i + 1] = g * r;
                    c = 1.0 / r;
                    s *= c;
                }
                let g_next = diagonal[i + 1] - p;
                r = (diagonal[i] - g_next) * s + 2.0 * c * b;
                p = s * r;
                diagonal[i + 1] = g_next + p;
                g = c * r - b;

                for k in 0..n {
                    let f_vec = eigenvectors[[k, i + 1]];
                    let zki = eigenvectors[[k, i]];
                    eigenvectors[[k, i + 1]] = s * zki + c * f_vec;
                    eigenvectors[[k, i]] = c * zki - s * f_vec;
                }
            }

            diagonal[l] -= p;
            off_diagonal[l] = g;
            off_diagonal[m] = 0.0;
        }
    }

    Ok(())
}

pub(crate) struct SymmetricEigenRuntime {
    _client: ComputeClient<ActiveRuntime>,
    sort_scratch: RefCell<EigenSortScratch>,
}

impl SymmetricEigenRuntime {
    pub(crate) fn new() -> Result<Self> {
        let client = default_client()?;
        ensure_f64_support(&client)?;
        Ok(Self {
            _client: client,
            sort_scratch: RefCell::new(EigenSortScratch::default()),
        })
    }

    #[allow(dead_code)]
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
                work_matrix: Array2::zeros((0, 0)),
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
                work_matrix: Array2::from_elem((1, 1), matrix[[0, 0]]),
            });
        }

        let dense_norm = dense_one_norm(matrix).max(1.0);
        let abstol = abstol.abs().max(64.0 * f64::EPSILON * dense_norm);
        let (mut diagonal, mut off_diagonal, mut eigenvectors) =
            householder_tridiagonalize(matrix)?;
        let work_matrix = tridiagonal_work_matrix(&diagonal, &off_diagonal);
        implicit_ql(&mut diagonal, &mut off_diagonal, &mut eigenvectors)?;

        let mut eigenvalues = Array1::from_vec(diagonal);
        if compute_vectors {
            refine_eigenpairs(matrix, &mut eigenvalues, &mut eigenvectors)?;
        } else {
            let mut values = eigenvalues.iter().copied().collect::<Vec<_>>();
            values.sort_by(|lhs, rhs| lhs.total_cmp(rhs));
            eigenvalues = Array1::from_vec(values);
            eigenvectors = Array2::zeros((n, 0));
        }

        let isuppz = if compute_vectors {
            tridiagonal_support_intervals(&eigenvectors, abstol)
        } else {
            Vec::new()
        };

        if eigenvalues.iter().any(|value| !value.is_finite())
            || eigenvectors.iter().any(|value| !value.is_finite())
            || work_matrix.iter().any(|value| !value.is_finite())
        {
            return Err(Error::Numerical(
                "CubeCL symmetric eigensolver produced non-finite values".to_string(),
            ));
        }

        Ok(SymmetricEigenOutput {
            eigenvalues,
            eigenvectors,
            isuppz,
            work_matrix,
        })
    }

    pub(crate) fn tridiagonal_eigensystem(
        &self,
        diagonal: &[Real],
        off_diagonal: &[Real],
        compute_vectors: bool,
        abstol: Real,
        compute_support: bool,
    ) -> Result<TridiagonalEigenOutput> {
        let n = diagonal.len();
        if n == 0 {
            return Ok(TridiagonalEigenOutput {
                eigenvalues: Array1::zeros(0),
                eigenvectors: Array2::zeros((0, 0)),
                isuppz: Vec::new(),
                work_matrix: Array2::zeros((0, 0)),
            });
        }
        if off_diagonal.len() + 1 != n {
            return Err(Error::InvalidInput(
                "tridiagonal_eigensystem: off-diagonal must have length n - 1".to_string(),
            ));
        }
        if !compute_vectors {
            let mut z = Array2::zeros((n, 0));
            let mut isuppz = vec![0; 2 * n.max(1)];
            let mut tryrac = false;
            let solved = dstemr(
                DstemrJobz::NoVecs,
                DstemrRange::All,
                diagonal,
                off_diagonal,
                &mut z,
                &mut isuppz,
                &mut tryrac,
            )?;
            return Ok(TridiagonalEigenOutput {
                eigenvalues: Array1::from_vec(solved.w),
                eigenvectors: Array2::zeros((n, 0)),
                isuppz: Vec::new(),
                work_matrix: tridiagonal_work_matrix(diagonal, &full_off_diagonal(off_diagonal)),
            });
        }
        if n <= 2 {
            let mut z = if compute_vectors {
                Array2::zeros((n, n))
            } else {
                Array2::zeros((n, 0))
            };
            let mut isuppz = vec![0; 2 * n.max(1)];
            let mut tryrac = false;
            let solved = dstemr(
                if compute_vectors {
                    DstemrJobz::Vecs
                } else {
                    DstemrJobz::NoVecs
                },
                DstemrRange::All,
                diagonal,
                off_diagonal,
                &mut z,
                &mut isuppz,
                &mut tryrac,
            )?;
            return Ok(TridiagonalEigenOutput {
                eigenvalues: Array1::from_vec(solved.w),
                eigenvectors: solved.z,
                isuppz: if compute_support {
                    solved.isuppz
                } else {
                    Vec::new()
                },
                work_matrix: tridiagonal_work_matrix(diagonal, &full_off_diagonal(off_diagonal)),
            });
        }

        let dense_norm = diagonal
            .iter()
            .map(|value| value.abs())
            .chain(off_diagonal.iter().map(|value| value.abs()))
            .fold(1.0_f64, Real::max);
        let abstol = abstol.abs().max(64.0 * f64::EPSILON * dense_norm);
        let mut ql_diagonal = diagonal.to_vec();
        let mut ql_off_diagonal = vec![0.0; n];
        for (index, value) in off_diagonal.iter().copied().enumerate() {
            ql_off_diagonal[index + 1] = value;
        }

        let work_matrix = tridiagonal_work_matrix(&ql_diagonal, &ql_off_diagonal);
        let mut eigenvectors = Array2::from_diag(&Array1::ones(n));
        implicit_ql(&mut ql_diagonal, &mut ql_off_diagonal, &mut eigenvectors)?;

        let mut eigenvalues = Array1::from_vec(ql_diagonal);
        let mut isuppz = if compute_vectors && compute_support {
            if !reorthonormalize_columns(&mut eigenvectors) {
                return Err(Error::Numerical(
                    "CubeCL tridiagonal eigensolver failed to reorthonormalize eigenvectors"
                        .to_string(),
                ));
            }
            tridiagonal_support_intervals(&eigenvectors, abstol)
        } else {
            if compute_vectors && !reorthonormalize_columns(&mut eigenvectors) {
                return Err(Error::Numerical(
                    "CubeCL tridiagonal eigensolver failed to reorthonormalize eigenvectors"
                        .to_string(),
                ));
            }
            Vec::new()
        };

        if compute_vectors {
            let mut scratch = self.sort_scratch.borrow_mut();
            sort_eigenpairs_by_value(
                &mut eigenvalues,
                &mut eigenvectors,
                if compute_support {
                    Some(isuppz.as_mut_slice())
                } else {
                    None
                },
                &mut scratch,
            );
        } else {
            let mut values = eigenvalues.iter().copied().collect::<Vec<_>>();
            values.sort_by(|lhs, rhs| lhs.total_cmp(rhs));
            eigenvalues = Array1::from_vec(values);
            eigenvectors = Array2::zeros((n, 0));
        }

        if eigenvalues.iter().any(|value| !value.is_finite())
            || eigenvectors.iter().any(|value| !value.is_finite())
            || work_matrix.iter().any(|value| !value.is_finite())
        {
            return Err(Error::Numerical(
                "CubeCL tridiagonal eigensolver produced non-finite values".to_string(),
            ));
        }

        Ok(TridiagonalEigenOutput {
            eigenvalues,
            eigenvectors,
            isuppz,
            work_matrix,
        })
    }
}

fn full_off_diagonal(off_diagonal: &[Real]) -> Vec<Real> {
    let mut values = vec![0.0; off_diagonal.len() + 1];
    for (index, value) in off_diagonal.iter().copied().enumerate() {
        values[index] = value;
    }
    values
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_cubecl_eigensolver_handles_diagonal_matrix() {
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
    fn test_cubecl_eigensolver_handles_dense_symmetric_matrix() {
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

    #[test]
    fn test_cubecl_eigensolver_reorthonormalizes_clustered_vectors() {
        let runtime = SymmetricEigenRuntime::new().unwrap();
        let matrix = array![
            [1.0, 1.0e-8, 2.0e-8],
            [1.0e-8, 1.0 + 1.0e-10, -3.0e-8],
            [2.0e-8, -3.0e-8, 2.0]
        ];
        let solved = runtime.symmetric_eigensystem(&matrix, true, 0.0).unwrap();
        let identity = solved.eigenvectors.t().dot(&solved.eigenvectors);
        let reconstructed = solved
            .eigenvectors
            .dot(&Array2::from_diag(&solved.eigenvalues))
            .dot(&solved.eigenvectors.t().to_owned());

        for row in 0..identity.nrows() {
            for col in 0..identity.ncols() {
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!(
                    (identity[[row, col]] - expected).abs() < 1e-10,
                    "orthogonality mismatch at ({row},{col}): {}",
                    identity[[row, col]]
                );
            }
        }
        for row in 0..matrix.nrows() {
            for col in 0..matrix.ncols() {
                assert!(
                    (reconstructed[[row, col]] - matrix[[row, col]]).abs() < 1e-9,
                    "reconstruction mismatch at ({row},{col}): {} vs {}",
                    reconstructed[[row, col]],
                    matrix[[row, col]]
                );
            }
        }
    }

    #[test]
    fn test_cubecl_tridiagonal_eigensolver_handles_diagonal_matrix() {
        let runtime = SymmetricEigenRuntime::new().unwrap();
        let solved = runtime
            .tridiagonal_eigensystem(&[2.0, 5.0], &[0.0], true, 0.0, true)
            .unwrap();

        assert!((solved.eigenvalues[0] - 2.0).abs() < 1e-12);
        assert!((solved.eigenvalues[1] - 5.0).abs() < 1e-12);
        let identity = solved.eigenvectors.t().dot(&solved.eigenvectors);
        assert!((identity[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((identity[[1, 1]] - 1.0).abs() < 1e-12);
        assert_eq!(solved.isuppz, vec![2, 2, 1, 1]);
    }

    #[test]
    fn test_cubecl_tridiagonal_eigensolver_handles_dense_tridiagonal_matrix() {
        let runtime = SymmetricEigenRuntime::new().unwrap();
        let solved = runtime
            .tridiagonal_eigensystem(&[3.0, 4.0, 6.0], &[0.25, -0.5], true, 0.0, true)
            .unwrap();
        let reconstructed = solved
            .eigenvectors
            .dot(&Array2::from_diag(&solved.eigenvalues))
            .dot(&solved.eigenvectors.t().to_owned());
        let expected = array![[3.0, 0.25, 0.0], [0.25, 4.0, -0.5], [0.0, -0.5, 6.0]];

        for row in 0..3 {
            for col in 0..3 {
                assert!((reconstructed[[row, col]] - expected[[row, col]]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn test_cubecl_tridiagonal_eigensolver_eigenvalues_only_uses_dstemr_path() {
        let runtime = SymmetricEigenRuntime::new().unwrap();
        let solved = runtime
            .tridiagonal_eigensystem(&[4.0, 1.0, 3.0, 2.0], &[0.0, 0.0, 0.0], false, 0.0, false)
            .unwrap();

        assert_eq!(solved.eigenvectors.ncols(), 0);
        assert!(solved.isuppz.is_empty());
        assert_eq!(solved.eigenvalues.len(), 4);
        assert!((solved.eigenvalues[0] - 1.0).abs() < 1e-12);
        assert!((solved.eigenvalues[1] - 2.0).abs() < 1e-12);
        assert!((solved.eigenvalues[2] - 3.0).abs() < 1e-12);
        assert!((solved.eigenvalues[3] - 4.0).abs() < 1e-12);
    }
}
