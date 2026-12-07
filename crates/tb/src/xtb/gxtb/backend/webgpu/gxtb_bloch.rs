//! Resident complex Bloch exchange. Explicit mesh and coefficient quadrature.
use super::*;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::gxtb::exchange::bloch::{Exchange, Matrix, Mesh};
    use nalgebra::Complex;
    use ndarray::Array2;
    #[test]
    fn webgpu_bloch_exchange_matches_complex_cpu_functional() {
        let context = WebGpuContext::request_blocking().unwrap();
        for dimensions in [[1, 1, 1], [3, 1, 1], [3, 2, 2]] {
            let mesh = Mesh::new(dimensions).unwrap();
            let count = mesh.len();
            let n = 3;
            let coordinates = (0..dimensions[0])
                .flat_map(|x| {
                    (0..dimensions[1]).flat_map(move |y| {
                        (0..dimensions[2]).map(move |z| [x as i32, y as i32, z as i32])
                    })
                })
                .collect::<Vec<_>>();
            let make = |kind: usize| {
                let images = coordinates
                    .iter()
                    .map(|r| {
                        Array2::from_shape_fn((n, n), |(i, j)| {
                            let raw = |r: [i32; 3], i: usize, j: usize| {
                                0.03 * ((r[0] * 7
                                    + r[1] * 3
                                    + r[2] * 5
                                    + i as i32 * 3
                                    + j as i32 * 11
                                    + 1) as f64)
                                    .sin()
                            };
                            let reverse =
                                std::array::from_fn(|a| (-r[a]).rem_euclid(dimensions[a] as i32));
                            0.5 * (raw(*r, i, j) + raw(reverse, j, i))
                                + if *r == [0; 3] && i == j {
                                    [1.0, 0.7, 0.5][kind]
                                } else {
                                    0.0
                                }
                        })
                    })
                    .collect::<Vec<_>>();
                mesh.transform(
                    n,
                    coordinates.iter().zip(&images).map(|(&r, a)| (r, a.view())),
                )
                .unwrap()
            };
            let s = make(0);
            let p = make(1);
            let gamma = make(2);
            let gamma_images = mesh.images(&gamma).unwrap();
            let upload = |label, blocks: &[Matrix]| {
                context
                    .create_storage(
                        label,
                        &blocks
                            .iter()
                            .flat_map(|a| a.iter().map(|z| [z.re as f32, z.im as f32]))
                            .collect::<Vec<_>>(),
                    )
                    .unwrap()
            };
            let sb = upload("Bloch test S", &s);
            let pb = context
                .create_output::<[f32; 2]>("Bloch test P", count * n * n)
                .unwrap();
            let initial = p
                .iter()
                .flat_map(|a| a.iter().map(|v| [v.re as f32, v.im as f32]))
                .collect::<Vec<_>>();
            context.write_buffer(&pb, 0, bytemuck::cast_slice(&initial));
            let gb = upload("Bloch test gamma", &gamma_images);
            let mut reference = Exchange::new(mesh, s, gamma).unwrap();
            let mut f = vec![Matrix::zeros((n, n)); count];
            let energy = reference.evaluate(&p, &mut f).unwrap();
            let graph = context
                .prepare_gxtb_bloch_exchange_f32(n, dimensions, &sb, &gb, &pb)
                .unwrap();
            let mut encoder = context.device.create_command_encoder(&Default::default());
            graph.encode(&mut encoder);
            context.queue.submit(Some(encoder.finish()));
            let actual = context
                .readback::<[f32; 2]>(&graph.fock, count * n * n, "Bloch exchange test")
                .unwrap();
            let max = actual
                .iter()
                .zip(f.iter().flat_map(|a| a.iter()))
                .map(|(a, b)| (Complex::new(a[0] as f64, a[1] as f64) - b).norm())
                .fold(0.0, f64::max);
            assert!(
                max < 2e-7,
                "Bloch exchange mesh={dimensions:?} error={max:e}"
            );
            let gpu_energy = (0..count)
                .map(|k| {
                    p[k].indexed_iter()
                        .map(|((i, j), v)| {
                            let a = actual[k * n * n + j * n + i];
                            (*v * Complex::new(a[0] as f64, a[1] as f64)).re
                        })
                        .sum::<f64>()
                })
                .sum::<f64>()
                * 0.5
                / count as f64;
            assert!((gpu_energy - energy).abs() < 2e-7);
            let mut gs = vec![Matrix::zeros((n, n)); count];
            reference.overlap_response(&p, &mut gs).unwrap();
            let mut encoder = context.device.create_command_encoder(&Default::default());
            graph.encode_overlap_response(&mut encoder);
            context.queue.submit(Some(encoder.finish()));
            let actual_gs = context
                .readback::<[f32; 2]>(
                    &graph.overlap_adjoint,
                    count * n * n,
                    "Bloch overlap response",
                )
                .unwrap();
            assert!(actual_gs
                .iter()
                .zip(gs.iter().flat_map(|a| a.iter()))
                .all(|(a, b)| (Complex::new(a[0] as f64, a[1] as f64) - b).norm() < 2e-7));
            let expected_kernel = reference.kernel_responses(&p, &coordinates).unwrap();
            let actual_kernel = context
                .readback::<[f32; 2]>(
                    &graph.kernel_adjoint,
                    count * n * n,
                    "Bloch kernel response",
                )
                .unwrap();
            assert!(actual_kernel
                .iter()
                .zip(expected_kernel.iter().flat_map(|a| a.iter()))
                .all(|(a, b)| (a[0] as f64 - b).abs() < 2e-7 && a[1] == 0.0));
            let changed: Vec<_> = p.iter().map(|a| a * Complex::new(0.73, 0.0)).collect();
            let bytes = changed
                .iter()
                .flat_map(|a| a.iter().map(|v| [v.re as f32, v.im as f32]))
                .collect::<Vec<_>>();
            context.write_buffer(&pb, 0, bytemuck::cast_slice(&bytes));
            let mut encoder = context.device.create_command_encoder(&Default::default());
            graph.encode(&mut encoder);
            context.queue.submit(Some(encoder.finish()));
            let second = context
                .readback::<[f32; 2]>(&graph.fock, count * n * n, "Bloch changed density")
                .unwrap();
            assert!(second.iter().zip(&actual).all(
                |(b, a)| (b[0] - 0.73 * a[0]).abs() < 2e-7 && (b[1] - 0.73 * a[1]).abs() < 2e-7
            ));
            let mut encoder = context.device.create_command_encoder(&Default::default());
            graph.encode_overlap_response(&mut encoder);
            context.queue.submit(Some(encoder.finish()));
            let changed_gs = context
                .readback::<[f32; 2]>(
                    &graph.overlap_adjoint,
                    count * n * n,
                    "Bloch changed overlap response",
                )
                .unwrap();
            let changed_kernel = context
                .readback::<[f32; 2]>(
                    &graph.kernel_adjoint,
                    count * n * n,
                    "Bloch changed kernel response",
                )
                .unwrap();
            assert!(changed_kernel
                .iter()
                .zip(&actual_kernel)
                .all(|(b, a)| (b[0] - 0.73 * 0.73 * a[0]).abs() < 2e-7));
            assert!(changed_gs
                .iter()
                .zip(&actual_gs)
                .all(|(b, a)| (b[0] - 0.73 * 0.73 * a[0]).abs() < 2e-7
                    && (b[1] - 0.73 * 0.73 * a[1]).abs() < 2e-7));
            assert!(context
                .gxtb_bloch_exchange_f32(n, [0, 1, 1], &sb, &gb, &pb)
                .is_err());
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    shape: [u32; 4],
    mesh: [u32; 4],
    values: [f32; 4],
}

#[cfg(test)]
pub(crate) struct BlochExchangeGraph {
    pub(crate) fock: wgpu::Buffer,
    pub(crate) overlap_adjoint: wgpu::Buffer,
    pub(crate) kernel_adjoint: wgpu::Buffer,
    response_start: usize,
    passes: Vec<resident_dispatch::ResidentDispatch>,
}
#[cfg(test)]
impl BlochExchangeGraph {
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        for step in &self.passes[..self.response_start] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&step.pipeline);
            pass.set_bind_group(0, &step.bind_group, &[]);
            pass.dispatch_workgroups(step.workgroups[0], step.workgroups[1], step.workgroups[2]);
        }
    }
    pub(crate) fn encode_overlap_response(&self, encoder: &mut wgpu::CommandEncoder) {
        for step in &self.passes[self.response_start..] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&step.pipeline);
            pass.set_bind_group(0, &step.bind_group, &[]);
            pass.dispatch_workgroups(step.workgroups[0], step.workgroups[1], step.workgroups[2]);
        }
    }
}

impl WebGpuContext {
    #[cfg(test)]
    pub(crate) fn gxtb_bloch_exchange_f32(
        &self,
        n: usize,
        mesh: [usize; 3],
        overlap: &wgpu::Buffer,
        gamma_images: &wgpu::Buffer,
        density: &wgpu::Buffer,
    ) -> Result<wgpu::Buffer> {
        let graph =
            self.prepare_gxtb_bloch_exchange_f32(n, mesh, overlap, gamma_images, density)?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        graph.encode(&mut encoder);
        self.queue.submit(Some(encoder.finish()));
        Ok(graph.fock)
    }

    #[cfg(test)]
    pub(crate) fn prepare_gxtb_bloch_exchange_f32(
        &self,
        n: usize,
        mesh: [usize; 3],
        overlap: &wgpu::Buffer,
        gamma_images: &wgpu::Buffer,
        density: &wgpu::Buffer,
    ) -> Result<BlochExchangeGraph> {
        let nk = mesh
            .iter()
            .try_fold(1usize, |a, &b| if b == 0 { None } else { a.checked_mul(b) })
            .filter(|&n| n <= 32768)
            .ok_or_else(|| Error::InvalidInput("invalid GPU Bloch mesh".into()))?;
        let len = n
            .checked_mul(n)
            .and_then(|a| a.checked_mul(nk))
            .filter(|&n| n > 0)
            .ok_or_else(|| Error::InvalidInput("invalid GPU Bloch extent".into()))?;
        let bytes = len
            .checked_mul(8)
            .ok_or_else(|| Error::InvalidInput("GPU Bloch byte extent overflow".into()))?
            as u64;
        to_u32(len, "Bloch matrix storage extent")?;
        if [overlap, gamma_images, density]
            .iter()
            .any(|b| b.size() != bytes)
        {
            return Err(Error::InvalidInput(
                "GPU Bloch buffer extent mismatch".into(),
            ));
        }
        let dimensions = [
            to_u32(mesh[0], "mesh")?,
            to_u32(mesh[1], "mesh")?,
            to_u32(mesh[2], "mesh")?,
            0,
        ];
        let shape = [
            to_u32(n, "Bloch AO count")?,
            to_u32(nk, "Bloch mesh size")?,
            0,
            0,
        ];
        let groups = linear_workgroups_2d(to_u32(len.div_ceil(64), "Bloch workgroups")?);
        let allocate = |label| self.create_output::<[f32; 2]>(label, len);
        let sp = allocate("Bloch SP")?;
        let ps = allocate("Bloch PS")?;
        let sps = allocate("Bloch SPS")?;
        let work0 = allocate("Bloch transform A")?;
        let work1 = allocate("Bloch transform B")?;
        let temporary = allocate("Bloch product")?;
        let fock = allocate("Bloch exchange Fock")?;
        let overlap_adjoint = allocate("Bloch exchange overlap adjoint")?;
        let kernel_adjoint = allocate("Bloch exchange kernel adjoint")?;
        let passes = std::cell::RefCell::new(Vec::new());
        let algebra = |mode: u32,
                       a: &wgpu::Buffer,
                       b: &wgpu::Buffer,
                       out: &wgpu::Buffer,
                       alpha: f32,
                       beta: f32|
         -> Result<()> {
            let params = self.create_uniform(
                "Bloch algebra params",
                &Params {
                    shape: [shape[0], shape[1], mode, 0],
                    mesh: dimensions,
                    values: [alpha, beta, 0.0, 0.0],
                },
            );
            passes
                .borrow_mut()
                .push(resident_dispatch::resident_dispatch(
                    self,
                    "Bloch algebra",
                    "gxtb_bloch_algebra_main",
                    &[(0, &params), (1, a), (2, b), (3, out)],
                    groups,
                )?);
            Ok(())
        };
        let contract = |source: &wgpu::Buffer| -> Result<wgpu::Buffer> {
            let mut current = source.clone();
            for inverse in [true, false] {
                if !inverse {
                    let target = if current == work0 { &work1 } else { &work0 };
                    algebra(1, &current, gamma_images, target, 1.0, 0.0)?;
                    current = target.clone();
                }
                for axis in 0..3 {
                    if mesh[axis] == 1 {
                        continue;
                    }
                    let target = if current == work0 { &work1 } else { &work0 };
                    let params = self.create_uniform(
                        "Bloch transform params",
                        &Params {
                            shape: [shape[0], shape[1], 0, axis as u32],
                            mesh: [
                                dimensions[0],
                                dimensions[1],
                                dimensions[2],
                                u32::from(inverse),
                            ],
                            values: [0.0; 4],
                        },
                    );
                    passes
                        .borrow_mut()
                        .push(resident_dispatch::resident_dispatch(
                            self,
                            "Bloch transform",
                            "gxtb_bloch_transform_main",
                            &[(0, &params), (1, &current), (3, target)],
                            groups,
                        )?);
                    current = target.clone();
                }
            }
            Ok(current)
        };
        let images = |source: &wgpu::Buffer, out: &wgpu::Buffer| -> Result<()> {
            let mut current = source.clone();
            for axis in 0..3 {
                if mesh[axis] == 1 {
                    continue;
                }
                let target = if current == work0 { &work1 } else { &work0 };
                let params = self.create_uniform(
                    "Bloch inverse response params",
                    &Params {
                        shape: [shape[0], shape[1], 0, axis as u32],
                        mesh: [dimensions[0], dimensions[1], dimensions[2], 1],
                        values: [0.0; 4],
                    },
                );
                passes
                    .borrow_mut()
                    .push(resident_dispatch::resident_dispatch(
                        self,
                        "Bloch inverse response",
                        "gxtb_bloch_transform_main",
                        &[(0, &params), (1, &current), (3, target)],
                        groups,
                    )?);
                current = target.clone();
            }
            if current == *out {
                Ok(())
            } else {
                algebra(2, &current, &current, out, 1.0, 0.0)
            }
        };
        algebra(0, overlap, density, &sp, 1.0, 0.0)?;
        algebra(0, density, overlap, &ps, 1.0, 0.0)?;
        algebra(0, &sp, overlap, &sps, 1.0, 0.0)?;
        let weighted = contract(&sp)?;
        algebra(0, &weighted, overlap, &fock, -0.125, 0.0)?;
        let weighted = contract(&sps)?;
        algebra(2, &weighted, &weighted, &fock, -0.125, 1.0)?;
        let weighted = contract(density)?;
        algebra(0, overlap, &weighted, &temporary, 1.0, 0.0)?;
        algebra(0, &temporary, overlap, &fock, -0.125, 1.0)?;
        let weighted = contract(&ps)?;
        algebra(0, overlap, &weighted, &fock, -0.125, 1.0)?;
        let response_start = passes.borrow().len();
        // The response recomputes products from its supplied density.
        algebra(0, overlap, density, &sp, 1.0, 0.0)?;
        algebra(0, density, overlap, &ps, 1.0, 0.0)?;
        let weighted = contract(&ps)?;
        algebra(0, &weighted, density, &overlap_adjoint, -0.125, 0.0)?;
        let weighted = contract(&sp)?;
        algebra(0, density, &weighted, &overlap_adjoint, -0.125, 1.0)?;
        let weighted = contract(density)?;
        algebra(0, &weighted, &sp, &overlap_adjoint, -0.125, 1.0)?;
        algebra(0, &ps, &weighted, &overlap_adjoint, -0.125, 1.0)?;
        algebra(0, &sp, overlap, &sps, 1.0, 0.0)?;
        images(&sp, &temporary)?;
        // In-place source transforms use separate scratch before the final copy.
        images(&ps, &ps)?;
        algebra(3, &temporary, &ps, &kernel_adjoint, -0.125, 0.0)?;
        images(density, &temporary)?;
        images(&sps, &sps)?;
        algebra(3, &temporary, &sps, &kernel_adjoint, -0.125, 1.0)?;
        Ok(BlochExchangeGraph {
            fock,
            overlap_adjoint,
            kernel_adjoint,
            response_start,
            passes: passes.into_inner(),
        })
    }
}
