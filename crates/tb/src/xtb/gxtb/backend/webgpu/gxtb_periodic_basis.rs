use super::*;
use crate::basis::BasisSet;
use crate::xtb::qvszp::gxtb_qvszp_basis_table;
use std::collections::BTreeMap;

#[derive(Debug)]
pub(in crate::scf::f32_native::webgpu) struct PeriodicBasis {
    pub(in crate::scf::f32_native::webgpu) layout: Vec<[u32; 4]>,
    pub(super) shells: wgpu::Buffer,
    pub(in crate::scf::f32_native::webgpu) forward: wgpu::Buffer,
    pub(in crate::scf::f32_native::webgpu) response_shells: wgpu::Buffer,
    pub(in crate::scf::f32_native::webgpu) response: wgpu::Buffer,
    pub(in crate::scf::f32_native::webgpu) minimum: Vec<f64>,
    pub(in crate::scf::f32_native::webgpu) nprim: usize,
    prepare: super::super::gxtb_resident_response::Step,
}

impl PeriodicBasis {
    pub(super) fn finite(
        context: &WebGpuContext,
        structure: &mctc::io::Structure,
        basis: &BasisSet,
        h0: &BasisSet,
        descriptors: &super::super::gxtb_resident_response::PeriodicDescriptors,
        bounds: &wgpu::Buffer,
        repulsion: &wgpu::Buffer,
    ) -> Result<([Self; 2], Step)> {
        let nat = structure.natoms;
        let table = crate::xtb::qvszp::shared_gxtb_basis_table();
        for b in [basis, h0] {
            if b.nsh_at.len() != nat || b.ish_at.len() != nat || b.nsh != b.sh2at.len()
                || b.nsh != b.nao_sh.len() || b.atomic_numbers.len() != nat
                || !(b.intcut as f32).is_finite() || b.intcut as f32 <= 0.0 || b.nsh == 0
            {
                return Err(Error::InvalidInput("invalid finite q-vSZP layout or cutoff".into()));
            }
        }
        if basis.iao_sh != h0.iao_sh || basis.nsh != h0.nsh {
            return Err(Error::InvalidInput("inconsistent finite dual-basis AO layout".into()));
        }
        let mut species = BTreeMap::new();
        let mut raw = Vec::new();
        let mut unique = Vec::new();
        let mut layout = Vec::with_capacity(basis.nsh);
        let mut indices = Vec::with_capacity(basis.nsh);
        let mut reverse = Vec::with_capacity(basis.nsh);
        let mut nprim = 0usize;
        for (atom, element) in structure.elements.iter().enumerate() {
            let z = usize::from(element.atomic_number());
            let element = table.element(z)
                .ok_or_else(|| Error::InvalidInput("missing finite q-vSZP template".into()))?;
            let count = xtb_table::NSHELL[z - 1];
            if count == 0 || count > 4 || count != element.shells.len()
                || [basis, h0].iter().any(|b| b.nsh_at[atom] != count
                    || b.ish_at[atom] != layout.len() || b.atomic_numbers[atom] != z)
            {
                return Err(Error::InvalidInput("inconsistent finite q-vSZP shell count".into()));
            }
            let first = *species.entry(z).or_insert(unique.len());
            for (l, shell) in element.shells.iter().enumerate() {
                let index = layout.len();
                if shell.angular != l || shell.primitives.is_empty()
                    || [basis, h0].iter().any(|b| b.sh2at.get(index) != Some(&atom)
                        || b.nao_sh.get(index) != Some(&(2 * l + 1)))
                {
                    return Err(Error::InvalidInput("invalid finite q-vSZP shell ownership".into()));
                }
                let length = to_u32(shell.primitives.len(), "finite primitive count")?;
                if first + l == unique.len() {
                    unique.push([to_u32(raw.len(), "template offset")?, length, l as u32,
                        (h0.intcut as f32).to_bits()]);
                    let scale = xtb_table::H0_QVSZP_EXP_SCALE[z - 1][l];
                    for p in &shell.primitives {
                        let words = [p.exponent, p.coefficient, p.charge_coefficient, scale].map(packed_words);
                        raw.push([words.map(|v| v[0]), words.map(|v| v[1])]);
                    }
                }
                indices.push([unique[first + l][0], to_u32(first + l, "template index")?]);
                let offset = to_u32(nprim, "primitive offset")?;
                layout.push([offset, length, l as u32, atom as u32]);
                reverse.push([atom as u32, offset, length, l as u32]);
                nprim = nprim.checked_add(shell.primitives.len())
                    .ok_or_else(|| Error::InvalidInput("finite primitive extent overflow".into()))?;
            }
        }
        if layout.len() != basis.nsh {
            return Err(Error::InvalidInput("incomplete finite q-vSZP layout".into()));
        }
        let count = to_u32(unique.len(), "finite template count")?;
        let shape = context.create_uniform("finite template dimensions",
            &[count, to_u32(raw.len(), "finite template primitives")?, (basis.intcut as f32).to_bits(), 0]);
        let unique_shells = context.create_storage("finite template shells", &unique)?;
        let source = context.create_storage("finite unnormalized primitives", &raw)?;
        let grams = context.create_output::<[[f32; 4]; 2]>("finite shared Gram matrices", unique.len())?;
        let normal = context.create_output::<[[f32; 4]; 2]>("finite normal templates", raw.len())?;
        let scaled = context.create_output::<[[f32; 4]; 2]>("finite H0 templates", raw.len())?;
        let init = Step::new(context, "gxtb_finite_basis_templates_main", &[
            (0, &shape), (2, &unique_shells), (5, &source), (8, &descriptors.status),
            (9, &normal), (10, &scaled), (11, &grams), (12, bounds), (13, repulsion),
        ], linear_workgroups_2d(div_ceil(count, 64)))?;
        let shells = context.create_storage("finite integral shells", &layout)?;
        let response_shells = context.create_storage("finite response shells", &reverse)?;
        let templates = context.create_storage("finite basis template indices", &indices)?;
        let count = to_u32(layout.len(), "finite shell count")?;
        let params = context.create_uniform("finite basis dimensions", &[count, 1, 0, 0]);
        let nprojectors: usize = basis.atomic_numbers.iter().map(|&z| xtb_table::ACP_NCHANNELS[z - 1]).sum();
        let make = |atoms: &wgpu::Buffer, raw: &wgpu::Buffer, extra: usize| -> Result<Self> {
            let forward = context.create_output::<[f32; 4]>("finite forward primitives", nprim)?;
            let response = context.create_output::<[f32; 4]>("finite response primitives", nprim + extra)?;
            let prepare = Step::new(context, "gxtb_periodic_basis_main", &[
                (0, &params), (1, atoms), (2, &shells), (3, &templates), (4, &grams),
                (5, raw), (6, &forward), (7, &response), (8, &descriptors.status),
            ], linear_workgroups_2d(div_ceil(count, 64)))?;
            Ok(Self {
                layout: layout.clone(), shells: shells.clone(), response_shells: response_shells.clone(),
                forward, response, minimum: Vec::new(), nprim, prepare,
            })
        };
        Ok(([
            make(descriptors.normal_atoms(), &normal, nprojectors)?,
            make(descriptors.h0_atoms(), &scaled, 0)?,
        ], init))
    }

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
