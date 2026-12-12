//! Blocked tridiagonalization + in-crate divide and conquer standard stage.

use super::Eigenvectors;
use crate::lapack::{
    dstedc::dstedc_with_scratch_vector_limit, dsterf::dsterf, scratch::ScratchPool,
    tridiag_lower::Tridiagonalizer,
};
use crate::timing::Timer;
use crate::{Real, Result};
use ndarray::Array2;

pub(super) struct Workspace {
    tridiag: Tridiagonalizer,
    dstedc: ScratchPool,
    values: Vec<Real>,
    offdiagonal: Vec<Real>,
}

impl Workspace {
    pub(super) fn new() -> Self {
        Self {
            tridiag: Tridiagonalizer::new(),
            dstedc: ScratchPool::new(),
            values: Vec::new(),
            offdiagonal: Vec::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve(
    a: &mut Array2<Real>,
    w: &mut [Real],
    requested: usize,
    selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    vectors: &mut Vec<Real>,
    d: &mut Vec<Real>,
    e: &mut Vec<Real>,
    ws: &mut Workspace,
) -> Result<Eigenvectors> {
    let n = a.nrows();
    let debug = diagnostic_env_var_os!("TB_DEBUG_EIGEN_TIMING").is_some();
    let started = Timer::start();
    // The row-major upper triangle is the column-major lower one.
    ws.tridiag
        .reduce(a.as_slice_mut().expect("caller checked standard layout"), n, d, e);
    let tridiag_ms = started.elapsed_ms();

    let mut count = requested;
    if let Some(selector) = selector {
        // The selector chooses from the eigenvalues, so they come first.
        ws.values.clear();
        ws.values.extend_from_slice(d);
        ws.offdiagonal.clear();
        ws.offdiagonal.extend_from_slice(e);
        dsterf(&mut ws.values, &mut ws.offdiagonal)?;
        count = selector(&ws.values, count).clamp(count, n);
    }

    // The child eigenbases need the full square. Reuse H X for them and
    // keep its stride when applying the reflectors to the requested prefix.
    let mut storage = std::mem::take(vectors);
    storage.resize(n * n, 0.0);
    let mut z = Array2::from_shape_vec((n, n), storage).expect("sized above");
    let stedc_started = Timer::start();
    let solved = dstedc_with_scratch_vector_limit('I', d, e, &mut z, count, &mut ws.dstedc);
    let stedc_ms = stedc_started.elapsed_ms();
    *vectors = z.into_raw_vec_and_offset().0;
    solved?;
    w[..n].copy_from_slice(d);

    let back_started = Timer::start();
    if count > 0 {
        let reflectors = a.as_slice().expect("caller checked standard layout");
        ws.tridiag.apply_q(reflectors, n, vectors, count, n)?;
    }
    if debug {
        eprintln!(
            "DBG_EIGEN_TIMING solver=portable phase=standard n={n} vectors={count} \
             tridiag_ms={tridiag_ms:.3} stedc_ms={stedc_ms:.3} householder_ms={:.3}",
            back_started.elapsed_ms()
        );
    }
    Ok(Eigenvectors {
        count,
        row_stride: n,
        col_stride: 1,
    })
}
