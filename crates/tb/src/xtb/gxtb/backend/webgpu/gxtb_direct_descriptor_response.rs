//! Geometry-owned EEQBC primal/transpose solves and q-vSZP reverse chain.
use super::*;
use crate::xtb::qvszp::{
    gxtb_h0_qvszp_effective_charge_parameters, gxtb_qvszp_effective_charge_parameters,
    qvszp_coordination_covalent_radius,
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EeqParams {
    counts: [u32; 4],
    ranges: [u32; 4],
    global_values: [f32; 4],
    options: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EeqPair {
    topology: [u32; 4],
    values: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LuParams {
    counts: [u32; 4],
    values: [f32; 4],
}

pub(super) struct Descriptors {
    pub(super) basis_atoms: [wgpu::Buffer; 2],
    params: wgpu::Buffer,
    atoms: wgpu::Buffer,
    pairs: wgpu::Buffer,
    images: wgpu::Buffer,
    states: wgpu::Buffer,
    couplings: wgpu::Buffer,
    matrix: wgpu::Buffer,
    records: wgpu::Buffer,
    factors: wgpu::Buffer,
    pivots: wgpu::Buffer,
    cn: wgpu::Buffer,
    constants: wgpu::Buffer,
}
impl Descriptors {
    pub(super) fn prepare(
        build: &mut Recorder<'_>,
        model: &Model,
        prepared: &PreparedSystem,
        structure: &Structure,
        cell: [[f32; 4]; 3],
    ) -> Result<Self> {
        if model.eeqbc_fragment_spec().is_some() || prepared.eeqbc_fragment_spec.is_some() {
            return Err(Error::InvalidInput(
                "resident GPU EEQBC-Fragment charge response is unavailable; use CPU f64".into(),
            ));
        }
        let nat = structure.natoms;
        let extent = nat
            .checked_add(1)
            .ok_or_else(|| Error::InvalidInput("EEQ extent overflow".into()))?;
        let parameters = model.eeqbc2025_parameters();
        let global = parameters.global;
        let topology = model
            .eeqbc2025()
            .resident_periodic_images_f32(structure, parameters)?;
        let mut images = topology.cn_images;
        let cn_count = images.len();
        let direct_start = images.len();
        let direct_count = topology.direct_images.len();
        images.extend_from_slice(&topology.direct_images);
        let ws_start = images.len();
        images.extend_from_slice(&topology.pair_images);
        let mut atoms = Vec::with_capacity(nat);
        let mut pairs = Vec::with_capacity(product(nat, nat)?);
        for (i, p) in structure.positions.iter().enumerate() {
            let z = usize::from(structure.elements[i].atomic_number());
            let e = parameters.element(z)?;
            atoms.push([
                [p.x as f32, p.y as f32, p.z as f32, 0.0],
                [
                    e.hardness as f32,
                    e.hardness_charge as f32,
                    e.radius as f32,
                    e.average_coordination_number as f32,
                ],
                [
                    e.electronegativity as f32,
                    e.electronegativity_cn as f32,
                    e.electronegativity_charge as f32,
                    e.capacitance as f32,
                ],
                [
                    e.covalent_radius as f32,
                    (mctc::data::pauling_en(z) / 3.98) as f32,
                    0.0,
                    0.0,
                ],
            ]);
            for j in 0..nat {
                let zj = usize::from(structure.elements[j].atomic_number());
                let ej = parameters.element(zj)?;
                let radius = mctc::data::vdw_pair_radius(z, zj)
                    .ok_or_else(|| Error::InvalidInput("missing EEQ pair VdW radius".into()))?
                    * 0.5
                    * (e.vdw_radius_scale + ej.vdw_radius_scale);
                let pair = i * nat + j;
                let first = topology.pair_offsets[pair] as usize;
                let end = topology.pair_offsets[pair + 1] as usize;
                pairs.push(EeqPair {
                    topology: [u32n(ws_start + first)?, u32n(end - first)?, 0, 0],
                    values: [radius as f32, 0.0, 0.0, 0.0],
                });
            }
        }
        let params = build.uniform(
            "EEQ direct response parameters",
            &EeqParams {
                counts: [u32n(nat)?, u32n(images.len())?, 0, u32n(cn_count)?],
                ranges: [u32n(direct_start)?, u32n(direct_count)?, 0, 0],
                global_values: [
                    global.radius_cn_scale as f32,
                    global.bond_capacity_decay as f32,
                    global.coordination_cutoff as f32,
                    global.coordination_steepness as f32,
                ],
                options: [
                    global.coordination_norm_exp as f32,
                    structure.total_charge as f32,
                    0.0,
                    0.0,
                ],
                cell,
            },
        );
        let atoms = build.storage("EEQ direct response raw atoms", &atoms)?;
        let pairs = build.storage("EEQ direct response integer pair topology", &pairs)?;
        let images = build.storage("EEQ direct response integer images", &images)?;
        let states = build.output::<[[f32; 4]; 4]>("EEQ direct response state", extent)?;
        let couplings =
            build.output::<[f32; 2]>("EEQ direct response couplings", product(nat, nat)?)?;
        let matrix =
            build.output::<f32>("EEQ direct constrained system", product(extent, extent)?)?;
        let records = build.output::<[f32; 32]>("EEQ direct response records", nat)?;
        let status = build.status.clone();
        let bindings = [
            (0, &params),
            (1, &atoms),
            (2, &pairs),
            (3, &images),
            (4, &states),
            (5, &couplings),
            (6, &matrix),
            (7, &records),
            (8, &status),
        ];
        for (entry, count) in [
            ("gxtb_eeqbc_descriptors_main", nat),
            ("gxtb_eeqbc_couplings_main", product(nat, nat)?),
            ("gxtb_eeqbc_system_main", extent),
        ] {
            build.invocations(entry, &bindings, count)?;
        }
        let factors =
            build.output::<f32>("EEQ direct pivoted factors", product(extent, extent)?)?;
        let pivots = build.output::<u32>("EEQ direct pivot indices", extent)?;
        let params_lu = build.uniform(
            "EEQ direct LU copy parameters",
            &lu_params(extent, 0, false)?,
        );
        let bindings_lu = [
            (0, &params_lu),
            (1, &matrix),
            (2, &factors),
            (3, &pivots),
            (4, &states),
            (5, &status),
        ];
        build.invocations(
            "gxtb_response_lu_copy_main",
            &bindings_lu,
            product(extent, extent)?,
        )?;
        for k in 0..extent {
            let params =
                build.uniform("EEQ direct pivot parameters", &lu_params(extent, k, false)?);
            let bindings = [
                (0, &params),
                (1, &matrix),
                (2, &factors),
                (3, &pivots),
                (4, &states),
                (5, &status),
            ];
            build.workgroups("gxtb_response_lu_pivot_main", &bindings, 1)?;
            build.steps.push(Step::new(
                build.context,
                "gxtb_response_lu_update_main",
                &bindings,
                [u32n(extent.div_ceil(8))?, u32n(extent.div_ceil(8))?, 1],
            )?);
        }
        build.workgroups("gxtb_response_lu_solve_main", &bindings_lu, 1)?;
        let parameters = gxtb_qvszp_effective_charge_parameters();
        let mut constants = Vec::with_capacity(nat);
        for e in &structure.elements {
            let z = usize::from(e.atomic_number());
            let normal = parameters[z - 1];
            let h0 = gxtb_h0_qvszp_effective_charge_parameters(z, normal)?;
            let pack = |p: crate::xtb::qvszp::QvszpEffectiveChargeParameters| {
                [p.k0 as f32, p.k1 as f32, p.k2 as f32, p.k3 as f32]
            };
            constants.push([pack(normal), pack(h0)]);
        }
        let cn = prepared
            .state
            .coordination_numbers()
            .qvszp()
            .iter()
            .map(|&v| {
                let hi = v as f32;
                [hi, (v - f64::from(hi)) as f32]
            })
            .collect::<Vec<_>>();
        let cn = build.storage("q-vSZP geometric coordination values", &cn)?;
        let constants = build.storage("q-vSZP dual descriptor constants", &constants)?;
        let normal = build.output::<[[f32; 4]; 2]>("q-vSZP device normal atoms", nat)?;
        let h0 = build.output::<[[f32; 4]; 2]>("q-vSZP device H0 atoms", nat)?;
        for (role, target) in [(0, &normal), (1, &h0)] {
            let params = build.uniform(
                "q-vSZP device descriptor parameters",
                &[[u32n(nat)?, role, 0, 0], [0; 4]],
            );
            build.invocations(
                "gxtb_response_qvszp_prepare_main",
                &[
                    (0, &params),
                    (1, &states),
                    (2, &cn),
                    (3, &constants),
                    (5, target),
                    (7, &status),
                ],
                nat,
            )?;
        }
        Ok(Self {
            basis_atoms: [normal, h0],
            params,
            atoms,
            pairs,
            images,
            states,
            couplings,
            matrix,
            records,
            factors,
            pivots,
            cn,
            constants,
        })
    }

    pub(super) fn reverse(
        &self,
        build: &mut Recorder<'_>,
        structure: &Structure,
        prepared: &PreparedSystem,
        positions: &wgpu::Buffer,
        cell: [[f32; 4]; 3],
        rows: Rows,
        output: &wgpu::Buffer,
    ) -> Result<()> {
        let nat = structure.natoms;
        let status = build.status.clone();
        let params = build.uniform(
            "q-vSZP dual reverse parameters",
            &[
                [u32n(nat)?, 0, 0, 0],
                [u32n(rows.normal_qeff)?, u32n(rows.h0_qeff)?, 0, 0],
            ],
        );
        let response = build.output::<[f32; 4]>("q-vSZP descriptor response", nat)?;
        build.invocations(
            "gxtb_response_qvszp_reverse_main",
            &[
                (0, &params),
                (1, &self.states),
                (2, &self.cn),
                (3, &self.constants),
                (4, output),
                (6, &response),
                (7, &status),
            ],
            nat,
        )?;
        let params = build.uniform(
            "EEQ transpose solve parameters",
            &lu_params(nat + 1, 0, true)?,
        );
        build.workgroups(
            "gxtb_response_lu_solve_main",
            &[
                (0, &params),
                (1, &self.matrix),
                (2, &self.factors),
                (3, &self.pivots),
                (4, &self.states),
                (5, &status),
            ],
            1,
        )?;
        let bindings = [
            (0, &self.params),
            (1, &self.atoms),
            (2, &self.pairs),
            (3, &self.images),
            (4, &self.states),
            (5, &self.couplings),
            (6, &self.matrix),
            (7, &self.records),
            (8, &status),
        ];
        for entry in [
            "gxtb_response_eeqbc_reverse_main",
            "gxtb_response_eeqbc_cn_reverse_main",
        ] {
            build.invocations(entry, &bindings, nat)?;
        }
        let mut routes = vec![Vec::new(); rows.len];
        for atom in 0..nat {
            for a in 0..3 {
                routes[rows.post_gradient + 3 * atom + a].push(u32n(32 * atom + a)?);
                for b in 0..3 {
                    routes[rows.post_sigma + 3 * a + b].push(u32n(32 * atom + 12 + 4 * a + b)?);
                }
            }
        }
        build.gather(&routes, product(nat, 32)?, &self.records, output, true)?;
        let params = build.uniform(
            "q-vSZP CN adjoint packing parameters",
            &[[u32n(nat)?, 0, 0, 0], [0; 4]],
        );
        let atoms = build.output::<GeometryAtom>("q-vSZP CN device adjoints", nat)?;
        build.invocations(
            "gxtb_response_basis_cn_pack_main",
            &[
                (0, &params),
                (2, positions),
                (3, &atoms),
                (4, &status),
                (5, &response),
            ],
            nat,
        )?;
        let lattice = &structure.lattice.as_ref().expect("validated cell").vectors;
        let inverse = lattice
            .try_inverse()
            .ok_or_else(|| Error::InvalidInput("singular q-vSZP CN cell".into()))?;
        let images = prepared
            .state
            .translations()
            .rows()
            .into_iter()
            .map(|v| integer_image(&inverse, [v[0], v[1], v[2]]))
            .collect::<Result<Vec<_>>>()?;
        let radii = structure
            .elements
            .iter()
            .map(|element| {
                qvszp_coordination_covalent_radius(usize::from(element.atomic_number()))
                    .ok_or_else(|| Error::InvalidInput("missing q-vSZP radius".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        // q-vSZP uses the complete caller-owned image list.  Derive one finite
        // shader cutoff that includes every noncentral pair/image without
        // materializing those tasks.
        let mut cutoff = 1.0_f64;
        for i in 0..nat {
            for j in 0..=i {
                for &image in &images {
                    let r = structure.positions[i]
                        - structure.positions[j]
                        - lattice * Vector3::new(
                            image[0] as f64,
                            image[1] as f64,
                            image[2] as f64,
                        );
                    let r2 = r.norm_squared();
                    if r2 >= 1.0e-12 {
                        cutoff = cutoff.max(r2.sqrt() + 1.0);
                    }
                }
            }
        }
        cn_response::append_windowed_domain(
            build,
            structure,
            &atoms,
            cell,
            &images,
            &radii,
            3.75,
            cutoff,
            0,
            rows.post_gradient,
            rows.post_cn,
            Some(rows.post_sigma),
            output,
        )
    }
}
fn lu_params(extent: usize, pivot: usize, transpose: bool) -> Result<LuParams> {
    Ok(LuParams {
        counts: [u32n(extent)?, u32n(pivot)?, u32::from(transpose), 0],
        // The EEQ assembly emits [B,1;1^T,0]. Select its validated exact
        // RHS gauge without changing pivot or original-system residual limits.
        values: [1e-12, 4e-5, 1e-7, 1.0],
    })
}
