//! Four exact one-index transforms, with packed symmetry between the two halves.
use super::*;

fn unpack_batch(n: usize, batch: usize, max_groups: u32) -> Result<usize> {
    let pairs = (max_groups as usize * 64) / (n * n);
    if pairs == 0 { return Err(invalid("CC transform row exceeds dispatch limit")); }
    Ok(batch.min(pairs))
}

const CC_RI_PAIR_TILE: usize = 16;

pub(super) struct CcTransform {
    input: wgpu::Buffer,
    first: wgpu::Buffer,
    second: wgpu::Buffer,
    half: wgpu::Buffer,
    pub(super) result: wgpu::Buffer,
    m: usize,
    batch: usize,
    owns_scratch: bool,
    owns_half: bool,
}
impl CcTransform {
    pub(super) fn new(gpu: &WgxtbGpu, m: usize) -> Result<Self> {
        Self::with_scratch(gpu, m, None)
    }

    pub(super) fn with_scratch(gpu: &WgxtbGpu, m: usize, shared: Option<&Self>) -> Result<Self> {
        let n = gpu.n;
        if m == 0 || m > n {
            return Err(invalid("invalid CC transform dimension"));
        }
        let mp = m * (m + 1) / 2;
        let per_pair = n * n + n * m + m * m;
        let batch = shared.map_or_else(
            || ((2 * 1024 * 1024 / 8) / per_pair).clamp(1, 64), |s| s.batch);
        let c = &gpu.context;
        let output = |label, len: usize| -> Result<wgpu::Buffer> {
            WgxtbGpu::check_len(c, len.max(1), 1)?;
            c.create_output::<Ds>(label, len.max(1))
        };
        if let Some(ri) = &gpu.ri {
            let tile_pairs = mp.min(CC_RI_PAIR_TILE).max(1);
            let (input, first, second, half) = if let Some(shared) = shared {
                if shared.m < m { return Err(invalid("shared CC scratch is too small")); }
                (shared.input.clone(), shared.first.clone(), shared.second.clone(), shared.half.clone())
            } else {
                (
                    output("CC RI pair_mo tile", tile_pairs * ri.n_sig.max(1))?,
                    output("CC RI L factor", mp * ri.naux_full.max(1))?,
                    output("CC RI L tile", tile_pairs * ri.naux_full.max(1))?,
                    output("CC RI unused half", 1)?,
                )
            };
            return Ok(Self {
                input,
                first,
                second,
                half,
                result: output("CC transformed MO pairs", mp * mp)?,
                m,
                batch,
                owns_scratch: shared.is_none(),
                owns_half: shared.is_none(),
            });
        }
        let (input, first, second) = if let Some(shared) = shared {
            if shared.m < m { return Err(invalid("shared CC scratch is too small")); }
            (shared.input.clone(), shared.first.clone(), shared.second.clone())
        } else {
            (output("CC unpacked pair slab", batch * n * n)?,
             output("CC first quarter slab", batch * n * m)?,
             output("CC second quarter slab", batch * m * m)?)
        };
        Ok(Self {
            input, first, second,
            half: output("CC packed half transform", gpu.pairs * mp)?,
            result: output("CC transformed MO pairs", mp * mp)?,
            m,
            batch,
            owns_scratch: shared.is_none(),
            owns_half: true,
        })
    }

    pub(super) fn encode_ri(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        mo: &wgpu::Buffer,
    ) -> Result<()> {
        let ri = gpu.ri.as_ref().ok_or_else(|| invalid("missing GPU RI operator"))?;
        let m = self.m;
        let mp = m * (m + 1) / 2;
        if mp == 0 || ri.n_sig == 0 || ri.naux_full == 0 {
            encoder.clear_buffer(&self.result, 0, None);
            return Ok(());
        }
        for p0 in (0..mp).step_by(CC_RI_PAIR_TILE) {
            let plen = (mp - p0).min(CC_RI_PAIR_TILE);
            let total = plen * ri.n_sig;
            let groups = total.div_ceil(64) as u32;
            if groups > gpu.context.limits().max_compute_workgroups_per_dimension {
                return Err(invalid("CC RI pair_mo dispatch exceeds device workgroup limits"));
            }
            let params = gpu.context.create_uniform(
                "CC RI pair_mo params",
                &[
                    m as u32,
                    ri.n_sig as u32,
                    (plen as u32) | ((p0 as u32) << 16),
                    0,
                ],
            );
            encoder.dispatch(
                &gpu.context,
                find_kernel("wgxtb_ri_cc_pair_mo_main")?,
                &[
                    (0, &params),
                    (1, mo),
                    (6, &self.input),
                    (9, &ri.ri_meta),
                ],
                [groups, 1, 1],
            );
            gpu.encode(
                encoder,
                "wgxtb_matmul_main",
                [plen, ri.naux_full, ri.n_sig, 0],
                &self.input,
                Some(&ri.b_full),
                &self.second,
            )?;
            encoder.copy_buffer_to_buffer(
                &self.second,
                0,
                &self.first,
                (p0 * ri.naux_full * size_of::<Ds>()) as u64,
                (plen * ri.naux_full * size_of::<Ds>()) as u64,
            );
        }
        gpu.encode(
            encoder,
            "wgxtb_matmul_main",
            [mp, mp, ri.naux_full, 2],
            &self.first,
            Some(&self.first),
            &self.result,
        )
    }
    pub(super) fn encode(
        &self,
        gpu: &WgxtbGpu,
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
                    find_kernel("wgxtb_ccsd_unpack_main")?,
                    &[(0, &shape), (1, source), (2, &self.input)],
                    [groups as u32, 1, 1],
                );
                gpu.encode(
                    encoder,
                    "wgxtb_matmul_main",
                    [n * width, m, n, 0],
                    &self.input,
                    Some(mo),
                    &self.first,
                )?;
                // first[(AO,slab),MO] is also first[AO,(slab,MO)].
                gpu.encode(
                    encoder,
                    "wgxtb_matmul_main",
                    [m, width * m, n, 1],
                    mo,
                    Some(&self.first),
                    &self.second,
                )?;
                encoder.dispatch(
                    &gpu.context,
                    find_kernel("wgxtb_ccsd_pack_main")?,
                    &[(0, &shape), (1, &self.second), (2, destination),
                      (3, &gpu.context.create_storage("CC unused pair indices", &[0u32])?)],
                    [(mp * width).div_ceil(64) as u32, 1, 1],
                );
            }
        }
        Ok(())
    }

    pub(super) fn encode_streamed(
        &self, gpu: &WgxtbGpu, encoder: &mut impl CommandSink, mo: &wgpu::Buffer,
    ) -> Result<()> {
        Self::encode_streamed_many(gpu, encoder, &[(self, mo)])
    }

    pub(super) fn encode_streamed_many(
        gpu: &WgxtbGpu, encoder: &mut impl CommandSink, transforms: &[(&Self, &wgpu::Buffer)],
    ) -> Result<()> {
        let Some((first, _)) = transforms.first() else { return Ok(()); };
        let source = gpu.eri_source.as_ref().ok_or_else(|| invalid("missing streamed ERI source"))?;
        let c = &gpu.context;
        let n = gpu.n;
        for (transform, _) in transforms { encoder.clear_buffer(&transform.half, 0, None); }
        encoder.submit(c);
        source.for_each_batch(first.batch, |indices, slab| {
            let width = indices.len();
            let packed = pack(slab)?;
            c.queue.write_buffer(&first.input, 0, bytemuck::cast_slice(&packed));
            // Each row uses its global packed AO-pair index. Shell pairs need
            // not occupy contiguous rows in the packed AO matrix.
            let rows: Vec<u32> = indices.iter().map(|&i| to_u32(i, "CC pair index")).collect::<Result<_>>()?;
            let rows = c.create_storage("CC streamed pair indices", &rows)?;
            for (transform, mo) in transforms {
                let m = transform.m;
                let mp = m * (m + 1) / 2;
                gpu.encode(encoder, "wgxtb_matmul_main", [n * width, m, n, 0],
                    &first.input, Some(mo), &transform.first)?;
                gpu.encode(encoder, "wgxtb_matmul_main", [m, width * m, n, 1],
                    mo, Some(&transform.first), &transform.second)?;
                let shape = c.create_uniform("CC streamed shape", &[n as u32, m as u32, width as u32, 0, 0, 1, 0, 0]);
                encoder.dispatch(c, find_kernel("wgxtb_ccsd_pack_main")?,
                    &[(0, &shape), (1, &transform.second), (2, &transform.half), (3, &rows)],
                    [(mp * width).div_ceil(64) as u32, 1, 1]);
            }
            // Submission orders reuse of the slab after its consumers.
            // Queue writes copy the staging data before this buffer is reused.
            encoder.submit(c);
            Ok(())
        })?;
        for (transform, mo) in transforms { transform.encode_second_half(gpu, encoder, mo)?; }
        Ok(())
    }

    fn encode_second_half(&self, gpu: &WgxtbGpu, encoder: &mut impl CommandSink, mo: &wgpu::Buffer) -> Result<()> {
        let (n, m) = (gpu.n, self.m);
        let mp = m * (m + 1) / 2;
        let batch = unpack_batch(n, self.batch, gpu.context.limits().max_compute_workgroups_per_dimension)?;
        let rows = gpu.context.create_storage("CC unused pair indices", &[0u32])?;
        for start in (0..mp).step_by(batch) {
            let width = (mp - start).min(batch);
            let shape = gpu.context.create_uniform("CC second half shape",
                &[n as u32, m as u32, width as u32, start as u32, 1, 0, 0, 0]);
            encoder.dispatch(&gpu.context, find_kernel("wgxtb_ccsd_unpack_main")?,
                &[(0, &shape), (1, &self.half), (2, &self.input)],
                [(width * n * n).div_ceil(64) as u32, 1, 1]);
            gpu.encode(encoder, "wgxtb_matmul_main", [n * width, m, n, 0],
                &self.input, Some(mo), &self.first)?;
            gpu.encode(encoder, "wgxtb_matmul_main", [m, width * m, n, 1],
                mo, Some(&self.first), &self.second)?;
            encoder.dispatch(&gpu.context, find_kernel("wgxtb_ccsd_pack_main")?,
                &[(0, &shape), (1, &self.second), (2, &self.result), (3, &rows)],
                [(mp * width).div_ceil(64) as u32, 1, 1]);
        }
        Ok(())
    }
}

impl Drop for CcTransform {
    fn drop(&mut self) {
        if self.owns_scratch {
            self.input.destroy();
            self.first.destroy();
            self.second.destroy();
        }
        if self.owns_half {
            self.half.destroy();
        }
        self.result.destroy();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cc_unpack_dispatch_boundary() {
        assert_eq!(unpack_batch(204, 100, 65535).unwrap(), 100);
        assert_eq!(unpack_batch(205, 100, 65535).unwrap(), 99);
        assert!(unpack_batch(2048, 1, 65535).is_err());
    }
    fn pair(i: usize, j: usize) -> usize {
        let a = i.max(j);
        a * (a + 1) / 2 + i.min(j)
    }
    #[test]
    fn wgxtb_gpu_streamed_integrals() {
        let (source, eri, n) = crate::xtb::wgxtb::EriSource::test_fixture();
        let m = 5;
        let mp = m * (m + 1) / 2;
        let mo = ndarray::Array2::from_shape_fn((n,m), |(i,j)|
            ((i * 7 + j * 11 + 3) as f64).sin() / 3.0);
        let expected = crate::xtb::wgxtb::transform_packed_ao_eri_pairs(&eri, n, &mo).unwrap();
        let mut gpu = WgxtbGpu::new(n, 1, &vec![0.0; 4*n], &eri).unwrap();
        gpu.eri_source = Some(source);
        let coeff = upload_ds(&gpu.context, "streamed test orbitals", mo.as_slice().unwrap()).unwrap();
        let transform = CcTransform::new(&gpu, m).unwrap();
        let small_mo = ndarray::Array2::from_shape_fn((n,3), |(i,j)| mo[[i,j]] * 0.7);
        let small_expected = crate::xtb::wgxtb::transform_packed_ao_eri_pairs(&eri, n, &small_mo).unwrap();
        let small_coeff = upload_ds(&gpu.context, "small streamed orbitals", small_mo.as_slice().unwrap()).unwrap();
        let small = CcTransform::with_scratch(&gpu, 3, Some(&transform)).unwrap();
        for _ in 0..2 {
            let mut encoder = gpu.context.device.create_command_encoder(&Default::default());
            CcTransform::encode_streamed_many(&gpu, &mut encoder, &[]).unwrap();
            CcTransform::encode_streamed_many(&gpu, &mut encoder,
                &[(&small, &small_coeff), (&transform, &coeff)]).unwrap();
            let actual = gpu.context.begin_readback_many(encoder,
                &[(&small.result, 6*6*8), (&transform.result, mp*mp*8)], "streamed transform test").unwrap()
                .finish(|s| Ok((unpack(s[0], 36)?, unpack(s[1], mp*mp)?))).unwrap();
            for (&got, &want) in actual.0.iter().zip(&small_expected).chain(actual.1.iter().zip(&expected)) {
                assert!((got-want).abs() < 2e-11*(1.0+want.abs()), "{got} != {want}");
            }
        }
    }
    #[test]
    fn wgxtb_gpu_staged_integrals() {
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
                WgxtbGpu::new(n, 1, &vec![0.0; 4 * n], &eri).expect("hardware WebGPU required");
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
