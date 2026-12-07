//! Occupation-preserving Rayleigh-Ritz materialization in the resident frame.
use super::*;

struct CanonicalBlock {
    params: wgpu::Buffer,
    size: usize,
    solver: BlockJacobiGraph,
}

pub(super) struct CanonicalizationGraph {
    blocks: Vec<CanonicalBlock>,
    levels: wgpu::Buffer,
}

impl CanonicalizationGraph {
    pub(super) fn new(context: &WebGpuContext, spectral: &ScfSpectralResident) -> Result<Self> {
        let n = spectral.n;
        let occupied = spectral.electron_counts[0] as usize;
        if spectral.nspin != 1
            || spectral.metric_repair.is_none()
            || occupied == 0
            || occupied >= n
            || spectral.electron_counts != [occupied as f32; 2]
        {
            return Err(Error::InvalidInput(
                "canonical blocks require a restricted integer-occupation metric frame".into(),
            ));
        }
        let channel = &spectral.channels[0];
        let levels = context.create_output::<f32>("canonical block levels", n)?;
        let mut blocks = Vec::with_capacity(2);
        for (offset, size) in [(0, occupied), (occupied, n - occupied)] {
            let params = context.create_uniform(
                "canonical occupation block",
                &[n as u32, size as u32, offset as u32, 0],
            );
            // Full-SCF scratch is dead during publication. Both blocks share
            // its matrix/vector planes. New storage is limited to block solver
            // schedules, norm partials, local rotations and O(n) eigenvalues.
            let solver = BlockJacobiGraph::new(
                context,
                &channel.projected,
                &channel.jacobi_vectors,
                &channel.sorted_vectors,
                &levels,
                size,
                16,
                1.0e-7,
            )?;
            blocks.push(CanonicalBlock {
                params,
                size,
                solver,
            });
        }
        Ok(Self { blocks, levels })
    }

    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        spectral: &ScfSpectralResident,
        fock: &wgpu::Buffer,
        control: &wgpu::Buffer,
    ) -> Result<()> {
        let channel = &spectral.channels[0];
        let repair = spectral
            .metric_repair
            .as_ref()
            .expect("canonical metric validated");
        let n = spectral.n as u32;
        for block in &self.blocks {
            let size = block.size as u32;
            let rectangle = [div_ceil(size, 16), div_ceil(n, 16), 1];
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let mut cursor = ResidentDispatchCursor::direct();
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_block_fc_main")?,
                &[
                    (0, &block.params),
                    (1, &channel.coefficients),
                    (2, fock),
                    (3, &repair.product),
                ],
                rectangle,
                &mut cursor,
            );
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_block_project_main")?,
                &[
                    (0, &block.params),
                    (1, &channel.coefficients),
                    (3, &repair.product),
                    (4, &channel.projected),
                ],
                [div_ceil(size, 16), div_ceil(size, 16), 1],
                &mut cursor,
            );
            block
                .solver
                .encode_in_pass_with_cursor(context, &mut pass, &mut cursor);
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_block_guard_main")?,
                &[
                    (0, &block.params),
                    (6, &self.levels),
                    (8, &block.solver.state),
                    (9, control),
                ],
                [1, 1, 1],
                &mut cursor,
            );
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_block_rotate_main")?,
                &[
                    (0, &block.params),
                    (1, &channel.coefficients),
                    (3, &repair.product),
                    (5, &channel.sorted_vectors),
                ],
                rectangle,
                &mut cursor,
            );
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_block_copy_main")?,
                &[
                    (0, &block.params),
                    (1, &channel.coefficients),
                    (3, &repair.product),
                    (6, &self.levels),
                    (7, &channel.eigenvalues),
                    (9, control),
                ],
                [div_ceil(n * size, 256), 1, 1],
                &mut cursor,
            );
        }
        Ok(())
    }
}

