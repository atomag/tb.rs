//! Perturbative triples, matched energy correction and unrelaxed density graph.
use super::*;

pub(super) struct CcPost {
    triples: wgpu::Buffer,
    triple_indices: wgpu::Buffer,
    coefficients: wgpu::Buffer,
    pub(super) rdm: wgpu::Buffer,
    pub(super) density_temp: wgpu::Buffer,
    pub(super) density_ao: wgpu::Buffer,
    triple_len: usize,
}
impl CcPost {
    pub(super) fn new(gpu: &RevgxtbGpu, l: &CcLayout) -> Result<Self> {
        let o = l.at(0);
        let v = l.at(1);
        let m = o + v;
        let mut indices = Vec::<[u32; 4]>::new();
        for a in 0..v {
            for b in 0..=a {
                for c in 0..=b {
                    indices.push([
                        a as u32,
                        b as u32,
                        c as u32,
                        if a == c {
                            6
                        } else if a == b || b == c {
                            2
                        } else {
                            1
                        },
                    ]);
                }
            }
        }
        let triple_len = indices
            .len()
            .checked_mul(o.pow(3))
            .ok_or_else(|| invalid("CC triples size overflow"))?;
        let output = |label, len| -> Result<wgpu::Buffer> {
            RevgxtbGpu::check_len(&gpu.context, len, 1)?;
            gpu.context.create_output::<Ds>(label, len)
        };
        Ok(Self {
            triples: output("revgxtb resident triples", 3 * triple_len)?,
            triple_indices: gpu
                .context
                .create_storage("revgxtb triples topology", &indices)?,
            // Identical coefficients to MatchedExternalWb97mV::evaluate_subspace_ccsd_t.
            coefficients: gpu.context.create_storage(
                "revgxtb CC correction coefficients",
                &pack(&[0.40, 2.2, 1.4, 4.5, 0.095])?,
            )?,
            rdm: output("revgxtb resident active density correction", m * m)?,
            density_temp: output("revgxtb resident density transform", gpu.n * m)?,
            density_ao: output("revgxtb resident AO density correction", gpu.n * gpu.n)?,
            triple_len,
        })
    }
    pub(super) fn encode(
        &self,
        cc: &ResidentRccsd,
        gpu: &RevgxtbGpu,
        encoder: &mut impl CommandSink,
    ) -> Result<()> {
        let parameters = &cc.parameters;
        let l = &cc.layout;
        let m = l.at(0) + l.at(1);
        cc.dispatch(
            gpu,
            encoder,
            "revgxtb_triples_build_main",
            parameters,
            &[
                (1, &cc.eris),
                (2, &cc.amplitudes),
                (3, &self.triples),
                (4, &self.triple_indices),
                (5, &cc.state),
            ],
            self.triple_len,
        )?;
        cc.dispatch(
            gpu,
            encoder,
            "revgxtb_triples_contract_main",
            parameters,
            &[
                (1, &cc.eris),
                (3, &self.triples),
                (4, &self.triple_indices),
                (5, &cc.state),
            ],
            self.triple_len,
        )?;
        cc.dispatch(
            gpu,
            encoder,
            "revgxtb_triples_reduce_main",
            parameters,
            &[(3, &self.triples), (5, &cc.state)],
            1,
        )?;
        cc.dispatch(
            gpu,
            encoder,
            "revgxtb_ccsd_correction_main",
            parameters,
            &[
                (1, &cc.eris),
                (2, &cc.amplitudes),
                (5, &cc.state),
                (8, &self.coefficients),
            ],
            1,
        )?;
        cc.dispatch(
            gpu,
            encoder,
            "revgxtb_rdm_inter_main",
            parameters,
            &[(2, &cc.amplitudes), (6, &cc.work)],
            (l.at(0) * l.at(0)).max(l.at(1) * l.at(1)),
        )?;
        cc.dispatch(
            gpu,
            encoder,
            "revgxtb_ccsd_rdm_main",
            parameters,
            &[(2, &cc.amplitudes), (6, &cc.work), (7, &self.rdm)],
            m * m,
        )
    }
}
