use super::*;
use crate::basis::BasisSet;
use crate::xtb::qvszp::gxtb_qvszp_basis_table;
use std::collections::BTreeMap;

#[derive(Debug)]
pub(in crate::scf::f32_native::webgpu) struct PeriodicBasis {
    pub(in crate::scf::f32_native::webgpu) layout: Vec<[u32; 4]>,
    pub(super) shells: wgpu::Buffer,
    pub(super) forward: wgpu::Buffer,
    pub(in crate::scf::f32_native::webgpu) response_shells: wgpu::Buffer,
    pub(in crate::scf::f32_native::webgpu) response: wgpu::Buffer,
    pub(in crate::scf::f32_native::webgpu) minimum: Vec<f64>,
    pub(in crate::scf::f32_native::webgpu) nprim: usize,
    prepare: super::super::gxtb_resident_response::Step,
}

impl PeriodicBasis {
    pub(super) fn new(
        context: &WebGpuContext,
        structure: &mctc::io::Structure,
        basis: &BasisSet,
        h0: bool,
        atoms: &wgpu::Buffer,
        status: &wgpu::Buffer,
    ) -> Result<Self> {
        let nat = structure.natoms;
        if nat == 0
            || structure.elements.len() != nat
            || basis.nsh_at.len() != nat
            || basis.ish_at.len() != nat
            || basis.nsh != basis.sh2at.len()
            || basis.nsh != basis.nao_sh.len()
            || atoms.size() != 32 * nat as u64
            || status.size() != 4
        {
            return Err(Error::InvalidInput("invalid periodic q-vSZP layout".into()));
        }
        let pack = |values: [f64; 4]| -> Result<[[f32; 4]; 2]> {
            let high = values.map(|value| value as f32);
            if !high.iter().all(|v| v.is_finite()) {
                return Err(Error::InvalidInput("nonfinite q-vSZP table".into()));
            }
            Ok([
                high,
                std::array::from_fn(|k| (values[k] - f64::from(high[k])) as f32),
            ])
        };
        let table = gxtb_qvszp_basis_table();
        let mut species = BTreeMap::new();
        let mut grams = Vec::new();
        let mut raw = Vec::new();
        let mut shells = Vec::new();
        let mut response_shells = Vec::new();
        let mut templates = Vec::new();
        let mut minimum = Vec::new();
        let mut nprim = 0usize;
        for (atom, element) in structure.elements.iter().enumerate() {
            let z = usize::from(element.atomic_number());
            if !species.contains_key(&z) {
                let descriptors = if h0 {
                    table.gxtb_h0_element_shell_descriptors(z)?
                } else {
                    table.gxtb_element_shell_descriptors(z)?
                };
                let mut layout = Vec::with_capacity(descriptors.len());
                for descriptor in descriptors {
                    let angular = descriptor.angular;
                    if angular > 3 || descriptor.primitives.is_empty() {
                        return Err(Error::InvalidInput("invalid q-vSZP shell".into()));
                    }
                    let start = to_u32(raw.len(), "basis source offset")?;
                    let mut gram = [0.0; 4];
                    let mut min_exp = f64::INFINITY;
                    for left in &descriptor.primitives {
                        if !(left.exponent as f32 > 0.0) {
                            return Err(Error::InvalidInput(
                                "invalid q-vSZP Gaussian exponent".into(),
                            ));
                        }
                        min_exp = min_exp.min(left.exponent);
                        raw.push(pack([
                            left.exponent,
                            left.base_coefficient,
                            left.charge_coefficient,
                            0.0,
                        ])?);
                        for right in &descriptor.primitives {
                            let exponent_sum = left.exponent + right.exponent;
                            let overlap = [1.0, 1.0, 3.0, 15.0][angular]
                                * std::f64::consts::PI.powf(1.5)
                                / (2.0_f64.powi(angular as i32)
                                    * exponent_sum.powf(angular as f64 + 1.5));
                            gram[0] += overlap * left.base_coefficient * right.base_coefficient;
                            gram[1] += overlap * left.base_coefficient * right.charge_coefficient;
                            gram[2] += overlap * left.charge_coefficient * right.charge_coefficient;
                        }
                    }
                    layout.push((
                        [start, to_u32(grams.len(), "basis Gram matrix")?],
                        min_exp,
                        angular,
                        descriptor.primitives.len(),
                    ));
                    grams.push(pack(gram)?);
                }
                species.insert(z, layout);
            }
            let layout = &species[&z];
            if basis.nsh_at[atom] != layout.len() || basis.ish_at[atom] != shells.len() {
                return Err(Error::InvalidInput("q-vSZP shell layout mismatch".into()));
            }
            for &(template, min_exp, angular, count) in layout {
                let shell = shells.len();
                if shell >= basis.nsh
                    || basis.sh2at[shell] != atom
                    || basis.nao_sh[shell] != 2 * angular + 1
                {
                    return Err(Error::InvalidInput("q-vSZP AO ownership mismatch".into()));
                }
                let first = to_u32(nprim, "basis primitive offset")?;
                let meta = [
                    first,
                    to_u32(count, "basis primitive count")?,
                    angular as u32,
                    atom as u32,
                ];
                shells.push(meta);
                response_shells.push([meta[3], meta[0], meta[1], meta[2]]);
                minimum.push(min_exp);
                templates.push(template);
                nprim = nprim
                    .checked_add(count)
                    .ok_or_else(|| Error::InvalidInput("basis primitive extent overflow".into()))?;
            }
        }
        if shells.len() != basis.nsh {
            return Err(Error::InvalidInput(
                "incomplete periodic q-vSZP shell layout".into(),
            ));
        }
        let count = to_u32(shells.len(), "periodic shell count")?;
        let params = context.create_uniform("periodic basis dimensions", &[count, 0, 0, 0]);
        let layout = shells;
        let shells = context.create_storage("periodic integral shells", &layout)?;
        let response_shells =
            context.create_storage("periodic response shells", &response_shells)?;
        let templates = context.create_storage("periodic basis template indices", &templates)?;
        let grams = context.create_storage("periodic basis Gram matrices", &grams)?;
        let raw = context.create_storage("periodic raw basis primitives", &raw)?;
        let forward = context.create_output::<[f32; 4]>("periodic forward primitives", nprim)?;
        let response = context.create_output::<[f32; 4]>("periodic response primitives", nprim)?;
        let prepare = super::super::gxtb_resident_response::Step::new(
            context,
            "gxtb_periodic_basis_main",
            &[
                (0, &params),
                (1, atoms),
                (2, &shells),
                (3, &templates),
                (4, &grams),
                (5, &raw),
                (6, &forward),
                (7, &response),
                (8, status),
            ],
            linear_workgroups_2d(div_ceil(count, 64)),
        )?;
        Ok(Self {
            layout,
            shells,
            forward,
            response_shells,
            response,
            minimum,
            nprim,
            prepare,
        })
    }
    pub(super) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.prepare.encode(context, encoder);
    }
}
