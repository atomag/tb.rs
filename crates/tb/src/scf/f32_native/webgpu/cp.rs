//! Float-float molecular coupled-perturbed solves. Only completed panels
//! cross back to the host, where the original f64 operator certifies them.
use super::*;
use ndarray::{Array2, ArrayView2};
use std::sync::Mutex;

pub(crate) struct ResidentCp {
    context: WebGpuContext,
    operator: Mutex<Option<wgpu::Buffer>>,
    panel_width: usize,
}

fn split(x: f64) -> Result<[f32; 2]> {
    let hi = x as f32;
    if !hi.is_finite() {
        return Err(Error::Numerical("nonfinite GPU response input".into()));
    }
    Ok([hi, (x - f64::from(hi)) as f32])
}

impl ResidentCp {
    pub(crate) fn new(context: &WebGpuContext, nao: usize) -> Self {
        // Bound temporary AO density and Fock panels independently of the
        // number of perturbations in the final solve.
        let panel_width = (2_097_152 / nao.saturating_mul(nao).max(1)).clamp(1, 64);
        Self {
            context: WebGpuContext(Arc::clone(&context.0)),
            operator: Mutex::new(None),
            panel_width,
        }
    }

    pub(crate) fn solve(
        &self,
        rhs: &Array2<f64>,
        tolerance: f64,
        iterations: usize,
        mut apply: impl FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    ) -> Result<(Array2<f64>, f64)> {
        let (n, columns) = rhs.dim();
        if rhs.is_empty() {
            return Ok((rhs.clone(), 0.0));
        }
        let ctx = &self.context;
        let limits = ctx.device.limits();
        let cap = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let elements = n.saturating_mul(n);
        let count = rhs.len();
        if elements.saturating_mul(8) as u64 > cap
            || count.saturating_mul(24) as u64 > cap
            || columns > limits.max_compute_workgroups_per_dimension as usize
        {
            return Err(Error::UnsupportedProperty(format!(
                "resident CP panel ({n} pairs, {columns} columns) exceeds device binding or dispatch limits; use the matrix-free CPU solver"
            )));
        }
        let mut cache = self
            .operator
            .lock()
            .map_err(|_| Error::Numerical("CP operator lock poisoned".into()))?;
        if cache.is_none() {
            let mut dense = vec![[0f32; 2]; elements];
            for start in (0..n).step_by(self.panel_width) {
                let width = self.panel_width.min(n - start);
                let mut basis = Array2::zeros((n, width));
                for k in 0..width {
                    basis[[start + k, k]] = 1.;
                }
                let panel = apply(basis.view())?;
                for ((i, k), &value) in panel.indexed_iter() {
                    dense[i * n + start + k] = split(value)?;
                }
            }
            if (0..n).any(|i| dense[i * n + i][0] <= 0.) {
                return Err(Error::Numerical("non-positive GPU CP diagonal".into()));
            }
            *cache = Some(ctx.create_storage("CP orbital operator", &dense)?);
        }
        let matrix = cache.as_ref().expect("prepared CP operator");
        let data = rhs
            .t()
            .iter()
            .copied()
            .map(split)
            .collect::<Result<Vec<_>>>()?;
        let b = ctx.create_storage("CP right hand sides", &data)?;
        let work = ctx.create_output::<[f32; 2]>("CP Krylov vectors", 3 * count)?;
        let x = ctx.create_output::<[f32; 2]>("CP amplitudes", count)?;
        let params = ctx.create_uniform(
            "CP controls",
            &[
                to_u32(n, "CP dimension")?,
                to_u32(iterations, "CP iteration limit")?,
                ((0.01 * tolerance) as f32).to_bits(),
                0u32,
            ],
        );
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident float-float CP solve"),
            });
        ctx.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_cp_solve_main")?,
            &[(0, &params), (1, matrix), (2, &b), (3, &work), (4, &x)],
            [columns as u32, 1, 1],
        );
        let values = ctx
            .begin_readback_many(encoder, &[(&x, count * 8)], "CP amplitudes")?
            .wait_decode(|slices| {
                pod_vec_from_bytes::<[f32; 2]>(slices[0], count, "CP amplitudes")
            })?;
        drop(cache);
        let answer = Array2::from_shape_fn((n, columns), |(i, k)| {
            let [hi, lo] = values[k * n + i];
            f64::from(hi) + f64::from(lo)
        });
        if !answer.iter().all(|x| x.is_finite()) {
            return Err(Error::Numerical("nonfinite GPU CP amplitudes".into()));
        }
        let check = apply(answer.view())?;
        let mut residual = 0f64;
        for (a, b) in check.iter().zip(rhs) {
            let err = (a - b).abs();
            if !err.is_finite() {
                return Err(Error::Numerical("nonfinite GPU CP residual".into()));
            }
            residual = residual.max(err);
        }
        if residual > tolerance {
            return Err(Error::Convergence(format!(
                "GPU CP residual {residual:e} exceeds {tolerance:e}"
            )));
        }
        Ok((answer, residual))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a native WebGPU adapter"]
    fn resident_float_float_cp_reuses_operator() {
        let context = WebGpuContext::request_blocking().unwrap();
        let solver = ResidentCp::new(&context, 20);
        // More than one row per lane and a partial final strip. The
        // off-diagonals require many iterations to reach the f64 certificate.
        let n = 97;
        let a = Array2::from_shape_fn((n, n), |(i, j)| match i.abs_diff(j) {
            0 => 2.25 + (i as f64).sin() * 0.05,
            1 => -1.,
            _ => 0.,
        });
        for cols in [3, 1] {
            let exact =
                Array2::from_shape_fn((n, cols), |(i, j)| ((i * (j + 1)) as f64 * 0.17).sin());
            let rhs = a.dot(&exact);
            let mut calls = 0;
            let (x, residual) = solver
                .solve(&rhs, 1e-11, 200, |panel| {
                    calls += 1;
                    Ok(a.dot(&panel))
                })
                .unwrap();
            assert_eq!(calls, if cols == 3 { 3 } else { 1 });
            assert!(residual < 1e-11);
            assert!(x.iter().zip(&exact).all(|(x, y)| (x - y).abs() < 1e-10));
        }
        let rhs = Array2::ones((n, 1));
        let result = solver.solve(&rhs, 1e-11, 1, |panel| Ok(a.dot(&panel)));
        assert!(matches!(result, Err(Error::Convergence(_))));
    }
}
