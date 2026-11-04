//! Four exact one-index transforms, with packed symmetry between the two halves.
use super::*;

pub(super) struct CcTransform {
    input: wgpu::Buffer,
    first: wgpu::Buffer,
    second: wgpu::Buffer,
    half: wgpu::Buffer,
    pub(super) result: wgpu::Buffer,
    m: usize,
    batch: usize,
}
impl CcTransform {
    pub(super) fn new(gpu: &RevgxtbGpu, m: usize) -> Result<Self> {
        let n = gpu.n;
        if m == 0 || m > n {
            return Err(invalid("invalid CC transform dimension"));
        }
        let mp = m * (m + 1) / 2;
        let per_pair = n * n + n * m + m * m;
        let batch = ((2 * 1024 * 1024 / 8) / per_pair).clamp(1, 64);
        let c = &gpu.context;
        let output = |label, len| -> Result<wgpu::Buffer> {
            RevgxtbGpu::check_len(c, len, 1)?;
            c.create_output::<Ds>(label, len)
        };
        Ok(Self {
            input: output("CC unpacked pair slab", batch * n * n)?,
            first: output("CC first quarter slab", batch * n * m)?,
            second: output("CC second quarter slab", batch * m * m)?,
            half: output("CC packed half transform", gpu.pairs * mp)?,
            result: output("CC transformed MO pairs", mp * mp)?,
            m,
            batch,
        })
    }
    pub(super) fn encode(
        &self,
        gpu: &RevgxtbGpu,
        encoder: &mut impl CommandSink,
        eri: &wgpu::Buffer,
        mo: &wgpu::Buffer,
    ) -> Result<()> {
        let n = gpu.n;
        let m = self.m;
        let mp = m * (m + 1) / 2;
        for phase in 0..2 {
            let pairs = if phase == 0 { gpu.pairs } else { mp };
            let source = if phase == 0 { eri } else { &self.half };
            let destination = if phase == 0 { &self.half } else { &self.result };
            for start in (0..pairs).step_by(self.batch) {
                let width = (pairs - start).min(self.batch);
                let groups = (width * n * n).div_ceil(64);
                if groups > gpu.context.limits().max_compute_workgroups_per_dimension as usize {
                    return Err(invalid("CC transform slab exceeds dispatch limit"));
                }
                let shape = gpu.context.create_uniform(
                    "CC transform slab shape",
                    &[
                        to_u32(n, "CC AO count")?,
                        to_u32(m, "CC MO count")?,
                        to_u32(width, "CC slab width")?,
                        to_u32(start, "CC first pair")?,
                        phase,
                        0,
                        0,
                        0,
                    ],
                );
                encoder.dispatch(
                    &gpu.context,
                    find_kernel("revgxtb_ccsd_unpack_main")?,
                    &[(0, &shape), (1, source), (2, &self.input)],
                    [groups as u32, 1, 1],
                );
                gpu.encode(
                    encoder,
                    "revgxtb_matmul_main",
                    [n * width, m, n, 0],
                    &self.input,
                    Some(mo),
                    &self.first,
                )?;
                // first[(AO,slab),MO] is also first[AO,(slab,MO)].
                gpu.encode(
                    encoder,
                    "revgxtb_matmul_main",
                    [m, width * m, n, 1],
                    mo,
                    Some(&self.first),
                    &self.second,
                )?;
                encoder.dispatch(
                    &gpu.context,
                    find_kernel("revgxtb_ccsd_pack_main")?,
                    &[(0, &shape), (1, &self.second), (2, destination)],
                    [(mp * width).div_ceil(64) as u32, 1, 1],
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pair(i: usize, j: usize) -> usize {
        let a = i.max(j);
        a * (a + 1) / 2 + i.min(j)
    }
    #[test]
    fn revgxtb_gpu_staged_integrals() {
        for (n, m) in [(3, 2), (12, 5)] {
            let np = n * (n + 1) / 2;
            let mp = m * (m + 1) / 2;
            let eri: Vec<_> = (0..np * (np + 1) / 2)
                .map(|i| ((i * 17 % 71) as f64 - 35.0) / 73.0)
                .collect();
            let mo: Vec<_> = (0..n * m)
                .map(|q| (((q / m) * 7 + (q % m) * 11 + 3) as f64).sin() / 3.0)
                .collect();
            let gpu =
                RevgxtbGpu::new(n, 1, &vec![0.0; 4 * n], &eri).expect("hardware WebGPU required");
            let ao = upload_ds(&gpu.context, "CC test AO integrals", &eri).unwrap();
            let coeff = upload_ds(&gpu.context, "CC test coefficients", &mo).unwrap();
            let transform = CcTransform::new(&gpu, m).unwrap();
            for _ in 0..2 {
                let mut encoder = gpu
                    .context
                    .device
                    .create_command_encoder(&Default::default());
                transform.encode(&gpu, &mut encoder, &ao, &coeff).unwrap();
                let actual = gpu
                    .context
                    .begin_readback_many(
                        encoder,
                        &[(&transform.result, mp * mp * 8)],
                        "CC transform test",
                    )
                    .unwrap()
                    .finish(|s| unpack(s[0], mp * mp))
                    .unwrap();
                for a in 0..m {
                    for b in 0..=a {
                        for c in 0..m {
                            for d in 0..=c {
                                let mut expected = 0.0;
                                for i in 0..n {
                                    for j in 0..n {
                                        for k in 0..n {
                                            for l in 0..n {
                                                expected += eri[pair(pair(i, j), pair(k, l))]
                                                    * mo[i * m + a]
                                                    * mo[j * m + b]
                                                    * mo[k * m + c]
                                                    * mo[l * m + d];
                                            }
                                        }
                                    }
                                }
                                let value = actual[pair(a, b) * mp + pair(c, d)];
                                assert!(
                                    (value - expected).abs() < 2e-11 * (1.0 + expected.abs()),
                                    "{n}/{m} {a}{b}{c}{d}: {value} != {expected}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
