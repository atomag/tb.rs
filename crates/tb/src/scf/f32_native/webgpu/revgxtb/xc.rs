//! Resident omegaB97M-V semilocal energy and exact first derivatives.
use super::*;

impl RevgxtbGpu {
    // moments[6*g+4] holds sigma * 2^64; output derivatives use physical units.
    pub(super) fn encode_wb97mv(
        &self,
        encoder: &mut impl CommandSink,
        grids: usize,
        moments: &wgpu::Buffer,
        potential: &wgpu::Buffer,
    ) -> Result<()> {
        let grids = to_u32(grids, "omegaB97M-V grid count")?;
        let groups = div_ceil(grids, 64);
        if groups > self.context.limits().max_compute_workgroups_per_dimension {
            return Err(invalid("omegaB97M-V grid count exceeds dispatch limit"));
        }
        let parameters = self
            .context
            .create_uniform("revgxtb omegaB97M-V shape", &[grids, 0, 0, 0]);
        encoder.dispatch(
            &self.context,
            find_kernel("revgxtb_wb97mv_main")?,
            &[
                (0, &parameters),
                (1, moments),
                (2, &self.wb97mv_constants),
                (3, potential),
            ],
            [groups, 1, 1],
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::revgxtb::evaluate_wb97mv_unpolarized;

    fn evaluate(gpu: &RevgxtbGpu, rho: &[f64], sigma: &[f64], tau: &[f64]) -> Vec<f64> {
        let mut values = vec![0.0; 6 * rho.len()];
        for i in 0..rho.len() {
            values[6 * i] = rho[i];
            values[6 * i + 4] = sigma[i] * 18446744073709551616.0;
            values[6 * i + 5] = tau[i];
        }
        let input = gpu
            .context
            .create_storage("semilocal test moments", &pack(&values).unwrap())
            .unwrap();
        let output = gpu
            .context
            .create_output::<Ds>("semilocal test output", 4 * rho.len())
            .unwrap();
        let mut encoder = gpu
            .context
            .device
            .create_command_encoder(&Default::default());
        gpu.encode_wb97mv(&mut encoder, rho.len(), &input, &output)
            .unwrap();
        gpu.context
            .begin_readback_many(
                encoder,
                &[(&output, 4 * rho.len() * size_of::<Ds>())],
                "semilocal test readback",
            )
            .unwrap()
            .finish(|s| unpack(s[0], 4 * rho.len()))
            .unwrap()
    }

    #[test]
    fn revgxtb_gpu_wb97mv_semilocal() {
        let gpu = RevgxtbGpu::new(1, 1, &[1.0; 4], &[1.0]).expect("hardware WebGPU required");
        let mut rho = vec![-1.0, 0.0, 0.9e-13, 1e-13, 2e-13, 2.001e-13];
        rho.extend((0..81).map(|i| 10.0_f64.powf(-12.0 + i as f64 * 0.1875)));
        let sigma: Vec<_> = rho
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                if i % 5 == 0 {
                    -1e-30
                } else {
                    r.max(0.0).powf(8.0 / 3.0) * (i % 7) as f64 * 3.0
                }
            })
            .collect();
        let tau: Vec<_> = rho
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                if i % 9 == 0 {
                    -1e-30
                } else {
                    r.max(0.0).powf(5.0 / 3.0) * (0.1 + (i % 11) as f64)
                }
            })
            .collect();
        let cpu = evaluate_wb97mv_unpolarized(&rho, &sigma, &tau).unwrap();
        let actual = evaluate(&gpu, &rho, &sigma, &tau);
        let mut largest = [0.0_f64; 4];
        for (component, reference) in [&cpu.exc, &cpu.vrho, &cpu.vsigma, &cpu.vtau]
            .iter()
            .enumerate()
        {
            for (i, &value) in reference.iter().enumerate() {
                let error = (actual[4 * i + component] - value).abs() / (1.0 + value.abs());
                largest[component] = largest[component].max(error);
                assert!(
                    error < 2e-10,
                    "component {component}, point {i}, rho={}, GPU={}, CPU={value}, error={error}",
                    rho[i],
                    actual[4 * i + component]
                );
            }
        }
        eprintln!("omegaB97M-V relative-scaled errors exc/rho/sigma/tau: {largest:?}");
        let inputs = [0.37, 0.019, 0.23];
        let analytical = evaluate(&gpu, &inputs[..1], &inputs[1..2], &inputs[2..]);
        let cpu_point =
            evaluate_wb97mv_unpolarized(&inputs[..1], &inputs[1..2], &inputs[2..]).unwrap();
        assert!((analytical[1] - cpu_point.vrho[0]).abs() < 1e-12);
        assert!((analytical[2] - cpu_point.vsigma[0]).abs() < 1e-12);
        assert!((analytical[3] - cpu_point.vtau[0]).abs() < 1e-12);
    }
}
