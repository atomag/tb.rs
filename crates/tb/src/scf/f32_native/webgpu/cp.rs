//! Float-float molecular coupled-perturbed solves. Only completed panels
//! cross back to the host, where the original f64 operator certifies them.
use super::*;
use ndarray::{Array2, ArrayView2};
use std::sync::Mutex;

pub(crate) struct CpFeatures<'a> {
    pub overlap: &'a Array2<f64>,
    pub nao: usize,
    pub orbitals: Vec<f64>,
    pub indices: Vec<u32>,
    pub factors: Vec<f64>,
    pub projection: Vec<Vec<(usize, f64)>>,
    pub weights: Vec<Vec<(usize, f64)>>,
}

struct Operator {
    matrix: wgpu::Buffer,
    // Encoded once and submitted alongside the first solve.
    assembly: Option<wgpu::CommandEncoder>,
}

pub(crate) struct ResidentCp {
    context: WebGpuContext,
    operator: Mutex<Option<Operator>>,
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

    /// Assemble I + T^t J T directly into the solver binding. The host
    /// supplies transition densities T and AO responses J T in small panels.
    pub(crate) fn assemble<const N: usize>(
        &self,
        n: usize,
        nao: usize,
        mut transition: impl FnMut(usize) -> [Array2<f64>; N],
        mut jacobian: impl FnMut(&[[Array2<f64>; N]]) -> Result<Vec<[Array2<f64>; N]>>,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut cache = self
            .operator
            .lock()
            .map_err(|_| Error::Numerical("CP operator lock poisoned".into()))?;
        if cache.is_some() {
            return Ok(());
        }
        let ctx = &self.context;
        let limits = ctx.device.limits();
        let cap = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let width = N * nao * (nao + 1) / 2;
        if n.saturating_mul(width.max(n)).saturating_mul(8) as u64 > cap {
            return Err(Error::UnsupportedProperty(format!(
                "CP assembly ({n} pairs, {width} AO components) exceeds GPU binding limit"
            )));
        }
        let mut left = Vec::with_capacity(n * width);
        let mut right = Vec::with_capacity(n * width);
        for start in (0..n).step_by(self.panel_width) {
            let density = (start..n.min(start + self.panel_width))
                .map(&mut transition)
                .collect::<Vec<_>>();
            let fock = jacobian(&density)?;
            if density.len() != fock.len() {
                return Err(Error::InvalidInput(
                    "CP response panel width mismatch".into(),
                ));
            }
            for (d, f) in density.iter().zip(&fock) {
                for s in 0..N {
                    for i in 0..nao {
                        for j in 0..i {
                            left.push(split(d[s][[i, j]])?);
                            right.push(split(f[s][[i, j]] + f[s][[j, i]])?);
                        }
                        left.push(split(d[s][[i, i]])?);
                        right.push(split(f[s][[i, i]])?);
                    }
                }
            }
        }
        let t = ctx.create_storage("CP transition densities", &left)?;
        let jt = ctx.create_storage("CP AO response", &right)?;
        let encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("CP assembly"),
            });
        *cache = Some(self.contract(encoder, n, width, &t, &jt)?);
        Ok(())
    }

    pub(crate) fn assemble_features(&self, features: CpFeatures<'_>) -> Result<()> {
        let mut cache = self
            .operator
            .lock()
            .map_err(|_| Error::Numerical("CP operator lock poisoned".into()))?;
        let ctx = &self.context;
        let n = features.factors.len();
        if n == 0 || cache.is_some() {
            return Ok(());
        }
        let width = features.weights.len();
        let limits = ctx.device.limits();
        let cap = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        if n.saturating_mul(width.max(n)).saturating_mul(8) as u64 > cap
            || width.div_ceil(64).max(n) > limits.max_compute_workgroups_per_dimension as usize
        {
            return Err(Error::UnsupportedProperty(format!(
                "GPU CP features ({n} pairs, {width} terms) exceed device limits"
            )));
        }
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("CP transition and response"),
            });
        let upload = |name, values: Vec<f64>| {
            ctx.create_storage(
                name,
                &values.into_iter().map(split).collect::<Result<Vec<_>>>()?,
            )
        };
        let t = ctx.create_output::<[f32; 2]>("CP transitions", n * width)?;
        let jt = ctx.create_output::<[f32; 2]>("CP response", n * width)?;
        let c = ctx.create_output::<[f32; 2]>("CP metric orbitals", 2 * features.orbitals.len())?;
        let coeff = upload("CP orbital coefficients", features.orbitals)?;
        let overlap = upload("CP metric", features.overlap.iter().copied().collect())?;
        let f = upload("CP pair factors", features.factors)?;
        let pairs = ctx.create_storage("CP pair indices", &features.indices)?;
        let a = features.nao as u32;
        let spins = features.indices[0];
        let metric = ctx.create_uniform("CP metric transform", &[a, spins, 0, 0]);
        ctx.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_cp_metric_main")?,
            &[(0, &metric), (1, &coeff), (2, &overlap), (4, &c)],
            [(a * a).div_ceil(64), spins, 1],
        );
        let controls = ctx.create_uniform("CP transitions", &[a, width as u32, 0, 0]);
        ctx.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_cp_transition_main")?,
            &[(0, &controls), (1, &c), (2, &f), (4, &t), (5, &pairs)],
            [(a * a).div_ceil(64), n as u32, 1],
        );
        let start = width - features.projection.len();
        for (offset, rows, input, output) in [
            (start, features.projection, &c, &t),
            (0, features.weights, &t, &jt),
        ] {
            let count = rows.len();
            let mut indices = vec![offset as u32, 0];
            let mut columns = Vec::new();
            let mut values = Vec::new();
            for row in rows {
                for (col, v) in row {
                    if v != 0. {
                        columns.push(col as u32);
                        values.push(split(v)?);
                    }
                }
                indices.push(columns.len() as u32);
            }
            indices.extend(columns);
            let index = ctx.create_storage("CP sparse rows", &indices)?;
            let data = ctx.create_storage("CP sparse values", &values)?;
            let control = ctx.create_uniform("CP sparse map", &[count as u32, width as u32, 0, 0]);
            ctx.encode_dispatch(
                &mut encoder,
                find_kernel("gxtb_cp_sparse_main")?,
                &[
                    (0, &control),
                    (1, input),
                    (2, &data),
                    (4, output),
                    (5, &index),
                ],
                [count.div_ceil(64) as u32, n as u32, 1],
            );
        }
        *cache = Some(self.contract(encoder, n, width, &t, &jt)?);
        Ok(())
    }

    fn contract(
        &self,
        mut encoder: wgpu::CommandEncoder,
        n: usize,
        width: usize,
        t: &wgpu::Buffer,
        jt: &wgpu::Buffer,
    ) -> Result<Operator> {
        let ctx = &self.context;
        let matrix = ctx.create_output::<[f32; 2]>("CP orbital operator", n * n)?;
        let controls = ctx.create_uniform("CP assembly", &[n as u32, width as u32, 0, 0]);
        let groups = n.div_ceil(8) as u32;
        ctx.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_cp_assemble_main")?,
            &[(0, &controls), (1, t), (2, jt), (4, &matrix)],
            [groups, groups, 1],
        );
        Ok(Operator {
            matrix,
            assembly: Some(encoder),
        })
    }
    pub(crate) fn solve(
        &self,
        rhs: &Array2<f64>,
        tolerance: f64,
        iterations: usize,
        relaxation: Option<&mut Array2<f64>>,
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
        let operator = cache
            .as_mut()
            .ok_or_else(|| Error::InvalidInput("missing GPU CP operator".into()))?;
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
        let mut encoder = operator.assembly.take().unwrap_or_else(|| {
            ctx.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("resident float-float CP solve"),
                })
        });
        ctx.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_cp_solve_main")?,
            &[
                (0, &params),
                (1, &operator.matrix),
                (2, &b),
                (3, &work),
                (4, &x),
            ],
            [columns as u32, 1, 1],
        );
        // B^t U shares both inputs with the solve. Encode before the
        // single readback so neither panel needs a second upload.
        let gram = if relaxation.is_some() {
            let size = columns * columns;
            if size * 8 > cap as usize {
                return Err(Error::UnsupportedProperty(
                    "CP relaxation exceeds GPU binding limit".into(),
                ));
            }
            let gram = ctx.create_output::<[f32; 2]>("CP relaxation", size)?;
            let controls = ctx.create_uniform(
                "CP relaxation",
                &[columns as u32, n as u32, (-1f32).to_bits(), 0],
            );
            let groups = columns.div_ceil(8) as u32;
            ctx.encode_dispatch(
                &mut encoder,
                find_kernel("gxtb_cp_assemble_main")?,
                &[(0, &controls), (1, &b), (2, &x), (4, &gram)],
                [groups, groups, 1],
            );
            Some(gram)
        } else {
            None
        };
        let mut outputs = vec![(&x, count * 8)];
        if let Some(g) = &gram {
            outputs.push((g, columns * columns * 8));
        }
        let values = ctx
            .begin_readback_many(encoder, &outputs, "CP amplitudes")?
            .wait_decode(|slices| {
                if let Some(block) = relaxation {
                    let panel = pod_vec_from_bytes::<[f32; 2]>(
                        slices[1],
                        columns * columns,
                        "CP relaxation",
                    )?;
                    let value = |i: usize, j: usize| {
                        let [hi, lo] = panel[i * columns + j];
                        f64::from(hi) + f64::from(lo)
                    };
                    *block = Array2::from_shape_fn((columns, columns), |(i, j)| {
                        0.5 * (value(i, j) + value(j, i))
                    });
                    if block.iter().any(|v| !v.is_finite()) {
                        return Err(Error::Numerical("nonfinite CP relaxation".into()));
                    }
                }
                pod_vec_from_bytes::<[f32; 2]>(slices[0], count, "CP amplitudes")
            })?;
        drop(cache);
        if values[..n].iter().any(|&v| v == [0.0, 1.0]) {
            return Err(Error::Numerical("non-positive GPU CP diagonal".into()));
        }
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
            solver
                .assemble(
                    n,
                    n,
                    |i| {
                        let mut d = Array2::zeros((n, n));
                        d[[i, i]] = 1.;
                        [d]
                    },
                    |density| {
                        calls += 1;
                        Ok(density
                            .iter()
                            .map(|[d]| [Array2::from_diag(&(a.dot(&d.diag()) - d.diag()))])
                            .collect())
                    },
                )
                .unwrap();
            let mut gram = Array2::zeros((0, 0));
            let (x, residual) = solver
                .solve(&rhs, 1e-11, 200, Some(&mut gram), |panel| {
                    calls += 1;
                    Ok(a.dot(&panel))
                })
                .unwrap();
            assert_eq!(calls, if cols == 3 { 3 } else { 1 });
            assert!(residual < 1e-11);
            assert!((&gram + &rhs.t().dot(&exact))
                .iter()
                .all(|v| v.abs() < 1e-9));
            assert!(x.iter().zip(&exact).all(|(x, y)| (x - y).abs() < 1e-10));
        }
        let rhs = Array2::ones((n, 1));
        let result = solver.solve(&rhs, 1e-11, 1, None, |panel| Ok(a.dot(&panel)));
        assert!(matches!(result, Err(Error::Convergence(_))));
    }
}
