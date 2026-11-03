//! Production composition of direct WGSL response owners.
//! Host work is limited to immutable tables, image membership and integer routing.
#[path = "gxtb_direct_anisotropy_response.rs"]
mod anisotropy_response;
#[path = "gxtb_direct_cn_response.rs"]
mod cn_response;
#[path = "gxtb_direct_d4_response.rs"]
mod d4_response;
#[path = "gxtb_direct_descriptor_response.rs"]
mod descriptor_response;
#[path = "gxtb_direct_h0_response.rs"]
mod h0_response;
#[path = "gxtb_direct_acp_response.rs"]
mod acp_response;
#[path = "gxtb_direct_gamma_response.rs"]
mod gamma_response;
#[cfg(test)]
#[path = "gxtb_direct_wiring_tests.rs"]
mod tests;
use super::*;
use crate::xtb::gxtb;
use crate::xtb::gxtb::response::resident::{Rows, Sources};
use crate::xtb::gxtb::{Model, PreparedSystem};
use mctc::io::Structure;
use nalgebra::{Matrix3, Vector3};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GeometryParams {
    counts: [u32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GeometryAtom {
    position: [f32; 4],
    descriptor: [f32; 4],
    coefficients: [f32; 4],
    adjoint: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GeometryTask {
    atoms: [u32; 4],
    image_j: [i32; 4],
    image_k: [i32; 4],
    p: [[f32; 4]; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StaticAtom {
    position_internal: [f32; 4],
    rep0: [f32; 4],
    rep1: [f32; 4],
    d4_charge: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TbShell {
    owner: [u32; 4],
    charge: [f32; 4],
    hardness: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TbParams {
    counts: [u32; 4],
    ewald: [u32; 4],
    tb3: [u32; 4],
    values: [f32; 4],
    switches: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AesParams {
    counts: [u32; 4],
    ewald: [u32; 4],
    damping: [f32; 4],
    weights: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AesTask {
    atoms: [u32; 4],
    parameters: [f32; 4],
}

pub(super) struct PhysicalResponse {
    pub(super) status: wgpu::Buffer,
    pub(super) storage_bytes: u64,
    steps: Vec<Step>,
    #[cfg(test)]
    stress_stages: Vec<(&'static str, usize)>,
    // A(R,L), its pivoted factorization, x and both q-vSZP descriptor atoms
    // are invariant for this geometry-bound graph. Reverse stages only update
    // the electronic RHS, z and scratch adjoints; they preserve these owners.
    descriptor_primal_steps: std::ops::Range<usize>,
    descriptor_primal_ready: bool,
    _buffers: Vec<wgpu::Buffer>,
}
impl PhysicalResponse {
    // Certify reuse only after the caller has checked every terminal status.
    // Recording or submitting commands alone cannot establish cache validity.
    pub(super) fn mark_accepted(&mut self) {
        self.descriptor_primal_ready = true;
    }

    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        mut encoder: wgpu::CommandEncoder,
    ) -> wgpu::CommandEncoder {
        encoder.clear_buffer(&self.status, 0, None);
        // Native backends retain per-pass resources until a command buffer completes.
        // Bound that lifetime independently of the number of atom/image shell pairs.
        // Queue ordering carries all scratch dependencies; no intermediate map or wait occurs.
        let mut encoded = 0usize;
        for (index, step) in self.steps.iter().enumerate() {
            if self.descriptor_primal_ready && self.descriptor_primal_steps.contains(&index) {
                continue;
            }
            // Cached stages may cross a submission boundary. Count executed
            // stages so a skipped interval cannot enlarge a native batch.
            if encoded != 0 && encoded % 128 == 0 {
                context.submit(encoder.finish());
                encoder = context
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("bounded direct response continuation"),
                    });
            }
            step.encode(context, &mut encoder);
            encoded += 1;
        }
        encoder
    }

    pub(super) fn new(
        context: &WebGpuContext,
        model: &Model,
        prepared: &PreparedSystem,
        structure: &Structure,
        d4: &crate::disp::d4::GxtbD4SRevResidentF32,
        sources: Sources,
        input: &wgpu::Buffer,
        rows: Rows,
        output: &wgpu::Buffer,
        final_output: &wgpu::Buffer,
        gamma_adjoint: Option<&wgpu::Buffer>,
        accuracy: f64,
    ) -> Result<Self> {
        let nat = structure.natoms;
        let basis = &prepared.acp_basis;
        if nat == 0
            || nat != rows.nat
            || nat != sources.nat
            || basis.nsh != sources.nsh
            || basis.nao() != sources.nao
            || model.atomic_numbers().len() != nat
            || structure.positions.len() != nat
            || d4.charge_parameters.len() != nat
            || d4.atm_atoms.len() != nat
            || d4.direct_coordination_numbers.len() != nat
            || prepared.state.coordination_numbers().internal().len() != nat
        {
            return Err(Error::InvalidInput(
                "direct response geometry/source layout mismatch".into(),
            ));
        }
        let lattice = structure
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("direct response requires a cell".into()))?
            .vectors;
        let inverse = lattice
            .try_inverse()
            .ok_or_else(|| Error::InvalidInput("singular direct response cell".into()))?;
        let cell = std::array::from_fn(|col| {
            std::array::from_fn(|row| {
                if row < 3 {
                    lattice[(row, col)] as f32
                } else {
                    0.0
                }
            })
        });
        let mut build = Recorder::new(context)?;
        #[cfg(test)]
        let mut stress_stages = Vec::new();
        let status = build.status.clone();
        let element = &model.repulsion().element;
        let cn = prepared.state.coordination_numbers().internal();
        let mut atoms = Vec::with_capacity(nat);
        let mut shells = Vec::with_capacity(basis.nsh);
        use crate::xtb::gxtb::charge::*;
        use crate::xtb::gxtb_xtb_param_data as table;
        for atom in 0..nat {
            let z = model.atomic_numbers()[atom]
                .checked_sub(1)
                .ok_or_else(|| Error::InvalidInput("invalid response element".into()))?;
            let pos = structure.positions[atom];
            atoms.push(StaticAtom {
                position_internal: [pos.x as f32, pos.y as f32, pos.z as f32, cn[atom] as f32],
                rep0: [
                    element.rep_alpha[z] as f32,
                    element.rep_cn[z] as f32,
                    element.rep_zeff[z] as f32,
                    element.rep_q[z] as f32,
                ],
                rep1: [
                    0.0,
                    d4.direct_coordination_numbers[atom],
                    d4.atm_atoms[atom][3],
                    table::AES_DIPOLE_SCALE[z] as f32,
                ],
                d4_charge: d4.charge_parameters[atom],
            });
        }
        for shell in 0..basis.nsh {
            let atom = basis.sh2at[shell];
            let local = shell - basis.ish_at[atom];
            let z = model.atomic_numbers()[atom];
            let required = |v: Option<f64>| {
                v.ok_or_else(|| Error::InvalidInput("unsupported direct response shell".into()))
            };
            shells.push(TbShell {
                owner: [u32n(atom)?, 0, 0, 0],
                charge: [
                    0.0,
                    required(gxtb_tb1_reference_shell_charge(z, local))? as f32,
                    required(gxtb_tb1_onsite_chemical_potential(z, local, 0.0))? as f32,
                    table::TB1_IPEA_CN[z - 1] as f32,
                ],
                hardness: [
                    required(gxtb_tb2_base_shell_hardness(z, local))? as f32,
                    table::TB2_HUBBARD_CN[z - 1] as f32,
                    required(gxtb_tb3_shell_hubbard_derivative(z, local))? as f32,
                    0.0,
                ],
            });
        }
        let params = build.uniform(
            "direct accepted state parameters",
            &[
                [u32n(nat)?, u32n(basis.nsh)?, 0, 0],
                [
                    u32n(sources.atom_charge)?,
                    u32n(sources.shell_charge)?,
                    u32n(sources.dipole)?,
                    u32n(sources.quadrupole)?,
                ],
            ],
        );
        let static_atoms = build.storage("direct static atoms", &atoms)?;
        let static_shells = build.storage("direct static shells", &shells)?;
        let rep_atoms = build.output::<GeometryAtom>("direct repulsion atoms", nat)?;
        let d4_atoms = build.output::<GeometryAtom>("direct D4 atoms", nat)?;
        let tb_atoms = build.output::<GeometryAtom>("direct TB atoms", nat)?;
        let tb_shells = build.output::<TbShell>("direct TB shells", basis.nsh)?;
        let aes_atoms = build.output::<GeometryAtom>("direct AES atoms", nat)?;
        let aes_moments = build.output::<[[f32; 4]; 3]>("direct AES moments", nat)?;
        build.invocations(
            "gxtb_response_state_pack_main",
            &[
                (0, &params),
                (1, input),
                (2, &static_atoms),
                (4, &rep_atoms),
                (5, &d4_atoms),
                (6, &tb_atoms),
                (8, &aes_atoms),
                (9, &aes_moments),
                (10, &status),
            ],
            nat,
        )?;
        build.invocations(
            "gxtb_response_shell_pack_main",
            &[
                (0, &params),
                (1, input),
                (3, &static_shells),
                (7, &tb_shells),
                (10, &status),
            ],
            basis.nsh,
        )?;

        // Preserve the exact prepared image set, including translated self pairs.
        let translations = prepared.state.translations();
        let images = translations
            .rows()
            .into_iter()
            .map(|v| integer_image(&inverse, [v[0], v[1], v[2]]))
            .collect::<Result<Vec<_>>>()?;
        let rep = &model.repulsion().parameters;
        let mut tasks = Vec::new();
        for i in 0..nat {
            for j in 0..=i {
                let p = rep.pairs[[model.element_ids()[j], model.element_ids()[i]]];
                for &image in &images {
                    if !within(structure, i, j, image, rep.cutoff) {
                        continue;
                    }
                    tasks.push(GeometryTask {
                        atoms: [u32n(i)?, u32n(j)?, 0, 2],
                        image_j: image,
                        image_k: [0; 4],
                        p: [
                            [
                                p.r_offset as f32,
                                p.inverse.first_order as f32,
                                p.inverse.scale as f32,
                                p.inverse.second_order as f32,
                            ],
                            [
                                p.inverse.third_order as f32,
                                p.inverse.fourth_order as f32,
                                p.damping.primary_exponent as f32,
                                p.damping.secondary_exponent as f32,
                            ],
                            [
                                p.damping.secondary_alpha_scale as f32,
                                p.damping.secondary_weight as f32,
                                0.0,
                                0.0,
                            ],
                            [rep.cutoff as f32, 0.0, 0.0, 0.0],
                        ],
                    });
                }
            }
        }
        const REPULSION_RECORD_BATCH: usize = 4096;
        let task_buffer = build.storage("direct repulsion image tasks", &tasks)?;
        let records = build.output::<[f32; 32]>(
            "direct repulsion bounded records",
            REPULSION_RECORD_BATCH,
        )?;
        for first in (0..tasks.len()).step_by(REPULSION_RECORD_BATCH) {
            let count = (tasks.len() - first).min(REPULSION_RECORD_BATCH);
            let params = build.uniform(
                "direct repulsion window parameters",
                &GeometryParams {
                    // PeriodicPairs: half weight for i == j, full otherwise.
                    counts: [u32n(count)?, u32n(nat)?, u32n(first)?, 1],
                    cell,
                },
            );
            build.invocations(
                "gxtb_response_repulsion_main",
                &[
                    (0, &params),
                    (1, &rep_atoms),
                    (2, &task_buffer),
                    (3, &records),
                    (4, &status),
                ],
                count,
            )?;
            let mut routes = vec![Vec::new(); rows.len];
            for (record, t) in tasks[first..first + count].iter().enumerate() {
                route_pair(&mut routes, rows, t.atoms, record * 32, false, true);
            }
            build.gather(&routes, product(count, 32)?, &records, output, true)?;
        }

        #[cfg(test)]
        stress_stages.push(("repulsion", build.steps.len()));
        let geometry = crate::coulomb::shell::periodic_shell_coulomb_geometry_f32(structure)?;
        let mut topology = EwaldImages::new(
            &lattice,
            &geometry.direct_translations,
            &geometry.reciprocal_translations,
            &geometry.ws_translations,
            &geometry.pair_offsets,
            &geometry.image_indices,
        )?;
        let tb3_start = topology.images.len();
        topology.images.extend_from_slice(&images);
        let image_buffer = build.storage("direct TB integer images", &topology.images)?;
        let second = gxtb::charge::SecondOrder::from_gxtb_tables(structure, basis, cn)?;
        let charge = &second.effective_coulomb().charge;
        const TB_RECORD_BATCH: usize = 4096;
        let records = build.output::<[f32; 32]>("direct TB bounded records", TB_RECORD_BATCH)?;
        for (kind, entry) in [
            (0, "gxtb_response_tb12_main"),
            (1, "gxtb_response_tb3_main"),
            (2, "gxtb_response_tb1_onsite_main"),
        ] {
            let mut tasks = Vec::new();
            for i in 0..basis.nsh {
                let partners = match kind {
                    0 => 0..i + 1,
                    1 => 0..basis.nsh,
                    _ => i..i + 1,
                };
                for j in partners {
                    let pair = basis.sh2at[i] * nat + basis.sh2at[j];
                    let [first, count] = topology.pairs[pair];
                    tasks.push([u32n(i)?, u32n(j)?, first, count]);
                }
            }
            let task_buffer = build.storage("direct TB shell tasks", &tasks)?;
            for first in (0..tasks.len()).step_by(TB_RECORD_BATCH) {
                let count = (tasks.len() - first).min(TB_RECORD_BATCH);
                let params = build.uniform(
                    "direct TB window parameters",
                    &TbParams {
                        counts: [
                            u32n(count)?,
                            u32n(nat)?,
                            u32n(basis.nsh)?,
                            u32n(topology.images.len())?,
                        ],
                        ewald: topology.ewald,
                        tb3: [
                            u32n(tb3_start)?,
                            u32n(images.len())?,
                            u32n(first)?,
                            0,
                        ],
                        values: [
                            geometry.alpha,
                            charge.rcut as f32,
                            GXTB_TB2_SCREENING_KX as f32,
                            GXTB_TB2_CN_SQRT_EPS as f32,
                        ],
                        switches: [
                            GXTB_TB1_DAMPING_STRENGTH as f32,
                            GXTB_TB1_CHARGE_OFFSET as f32,
                            GXTB_TB1_ERF_SCALE as f32,
                            GXTB_TB1_CN_SQRT_SHIFT as f32,
                        ],
                        cell,
                    },
                );
                build.invocations(
                    entry,
                    &[
                        (0, &params),
                        (1, &tb_atoms),
                        (2, &tb_shells),
                        (3, &task_buffer),
                        (4, &image_buffer),
                        (5, &records),
                        (6, &status),
                    ],
                    count,
                )?;
                let mut routes = vec![Vec::new(); rows.len];
                for (record, t) in tasks[first..first + count].iter().enumerate() {
                    route_pair(
                        &mut routes,
                        rows,
                        [
                            u32n(basis.sh2at[t[0] as usize])?,
                            u32n(basis.sh2at[t[1] as usize])?,
                            0,
                            2,
                        ],
                        record * 32,
                        true,
                        true,
                    );
                }
                build.gather(&routes, product(count, 32)?, &records, output, true)?;
            }
        }

        #[cfg(test)]
        stress_stages.push(("tb", build.steps.len()));
        let aes = model.aes_from_pre_scf_state_with_gxtb_defaults(structure, &prepared.state)?;
        let geometry = crate::coulomb::multipole::periodic_multipole_geometry_f32(structure)?;
        let topology = EwaldImages::new(
            &lattice,
            &geometry.direct_translations,
            &geometry.reciprocal_translations,
            &geometry.ws_translations,
            &geometry.pair_offsets,
            &geometry.image_indices,
        )?;
        let mut tasks = Vec::new();
        for i in 0..nat {
            for j in 0..=i {
                let [first, count] = topology.pairs[i * nat + j];
                tasks.push(AesTask {
                    atoms: [u32n(i)?, u32n(j)?, first, count],
                    parameters: [aes.reference_distances()[[i, j]] as f32, 0.0, 0.0, 0.0],
                });
            }
        }
        let d = aes.damping_parameters();
        let w = aes.term_weights();
        let params = build.uniform(
            "direct AES parameters",
            &AesParams {
                counts: [
                    u32n(tasks.len())?,
                    u32n(nat)?,
                    u32n(topology.images.len())?,
                    1,
                ],
                ewald: topology.ewald,
                damping: [d.k3 as f32, d.k5 as f32, d.k3s as f32, d.k5s as f32],
                weights: [
                    w.charge_dipole as f32,
                    w.dipole_dipole as f32,
                    w.charge_quadrupole as f32,
                    geometry.alpha,
                ],
                cell,
            },
        );
        let task_buffer = build.storage("direct AES atom tasks", &tasks)?;
        let image_buffer = build.storage("direct AES integer images", &topology.images)?;
        let records = build.output::<[f32; 32]>("direct AES records", tasks.len())?;
        build.invocations(
            "gxtb_response_aes_main",
            &[
                (0, &params),
                (1, &aes_atoms),
                (2, &aes_moments),
                (3, &task_buffer),
                (4, &image_buffer),
                (5, &records),
                (6, &status),
            ],
            tasks.len(),
        )?;
        let mut routes = vec![Vec::new(); rows.len];
        for (record, t) in tasks.iter().enumerate() {
            route_pair(
                &mut routes,
                rows,
                [t.atoms[0], t.atoms[1], 0, 2],
                record * 32,
                true,
                true,
            );
        }
        build.gather(&routes, product(tasks.len(), 32)?, &records, output, true)?;
        // DQ/QQ are absolutely convergent real-space sums with their own
        // numerical support, independent of the lower-rank Ewald mesh.
        let higher_images = aes.higher_rank_images(structure)?.into_iter()
            .map(|r| integer_image(&inverse, r)).collect::<Result<Vec<_>>>()?;
        let higher_image_count = u32n(higher_images.len())?;
        let cutoff = aes.periodic_higher_rank_cutoff();
        let higher_tasks = tasks.iter().map(|t| AesTask {
            atoms: [t.atoms[0], t.atoms[1], 0, higher_image_count],
            parameters: t.parameters,
        }).collect::<Vec<_>>();
        let higher_params = build.uniform("direct AES DQ/QQ parameters", &AesParams {
            // Match higher_rank_derivatives' full deformation tensor; any
            // physical symmetric-strain projection belongs after composition.
            counts: [u32n(higher_tasks.len())?, u32n(nat)?, u32n(higher_images.len())?, 0],
            ewald: [0;4], damping: [d.k7 as f32,d.k9 as f32,d.k7s as f32,d.k9s as f32],
            weights: [w.dipole_quadrupole as f32,w.quadrupole_quadrupole as f32,cutoff[0] as f32,cutoff[1] as f32], cell,
        });
        let higher_tasks_buffer=build.storage("direct AES DQ/QQ tasks",&higher_tasks)?;
        let higher_images_buffer=build.storage("direct AES DQ/QQ images",&higher_images)?;
        build.invocations("gxtb_response_aes_higher_main", &[
            (0,&higher_params),(1,&aes_atoms),(2,&aes_moments),(3,&higher_tasks_buffer),
            (4,&higher_images_buffer),(5,&records),(6,&status),
        ],higher_tasks.len())?;
        build.gather(&routes,product(higher_tasks.len(),32)?,&records,output,true)?;
        #[cfg(test)]
        stress_stages.push(("aes", build.steps.len()));
        d4_response::append(&mut build, structure, d4, &d4_atoms, cell, rows, output)?;
        #[cfg(test)]
        stress_stages.push(("d4", build.steps.len()));
        let descriptor_primal_start = build.steps.len();
        let descriptors = descriptor_response::Descriptors::prepare(
            &mut build, model, prepared, structure, cell,
        )?;
        let descriptor_primal_steps = descriptor_primal_start..build.steps.len();
        h0_response::append(
            &mut build,
            structure,
            prepared,
            accuracy,
            sources,
            input,
            rows,
            output,
            cell,
            &descriptors.basis_atoms,
        )?;
        #[cfg(test)]
        stress_stages.push(("h0", build.steps.len()));
        acp_response::append(&mut build, structure, prepared, sources, input, rows, output, cell)?;
        #[cfg(test)]
        stress_stages.push(("acp", build.steps.len()));
        cn_response::append(
            &mut build, structure, prepared, &rep_atoms, cell, rows, output,
        )?;
        #[cfg(test)]
        stress_stages.push(("h0_cn", build.steps.len()));
        anisotropy_response::append(&mut build, structure, &rep_atoms, cell, rows, output)?;
        #[cfg(test)]
        stress_stages.push(("anisotropy", build.steps.len()));
        descriptors.reverse(
            &mut build, structure, prepared, &rep_atoms, cell, rows, output,
        )?;
        if let Some(radii)=prepared.gamma_exchange_truncation {
            let adjoint=gamma_adjoint.ok_or_else(||Error::InvalidInput("fixed-radius response is missing its Gamma adjoint".into()))?;
            gamma_response::append(&mut build,structure,basis,radii,adjoint,rows,output)?;
        }
        #[cfg(test)]
        stress_stages.push(("gamma_radial",build.steps.len()));
        build.gather(
            &final_routes(rows)?,
            product(rows.len, 2)?,
            output,
            final_output,
            false,
        )?;
        let mut graph = build.finish();
        graph.descriptor_primal_steps = descriptor_primal_steps;
        #[cfg(test)]
        { graph.stress_stages = stress_stages; }
        Ok(graph)
    }
}

// Each source row is a double-single pair, so route both components.
// Sigma contains physical image/strain derivatives accumulated by every owner;
// atomic gradients cannot stand in for a periodic virial.
fn final_routes(rows: Rows) -> Result<Vec<Vec<u32>>> {
    let mut routes = vec![Vec::new(); rows.final_len()];
    let mut add = |target: usize, source: usize| -> Result<()> {
        routes[target].extend([u32n(2 * source)?, u32n(2 * source + 1)?]);
        Ok(())
    };
    add(0, 0)?;
    for atom in 0..rows.nat {
        for axis in 0..3 {
            add(1 + 3 * atom + axis, rows.pre_gradient + 3 * atom + axis)?;
            add(1 + 3 * atom + axis, rows.post_gradient + 3 * atom + axis)?;
        }
    }
    for c in 0..9 {
        add(1 + 3 * rows.nat + c, rows.post_sigma + c)?;
    }
    Ok(routes)
}

struct Recorder<'a> {
    context: &'a WebGpuContext,
    status: wgpu::Buffer,
    buffers: Vec<wgpu::Buffer>,
    steps: Vec<Step>,
    buffer_bytes_by_label: std::collections::BTreeMap<&'static str, u64>,
}
impl<'a> Recorder<'a> {
    fn new(context: &'a WebGpuContext) -> Result<Self> {
        let status = context.create_output::<u32>("direct response status", 1)?;
        let buffer_bytes_by_label = std::collections::BTreeMap::from([
            ("direct response status", status.size()),
        ]);
        Ok(Self {
            context,
            status: status.clone(),
            buffers: vec![status],
            steps: Vec::new(),
            buffer_bytes_by_label,
        })
    }
    fn keep(&mut self, label: &'static str, buffer: wgpu::Buffer) -> wgpu::Buffer {
        *self.buffer_bytes_by_label.entry(label).or_default() += buffer.size();
        self.buffers.push(buffer.clone());
        buffer
    }
    fn uniform<T: Pod>(&mut self, label: &'static str, value: &T) -> wgpu::Buffer {
        let b = self.context.create_uniform(label, value);
        self.keep(label, b)
    }
    fn storage<T: Pod + Zeroable>(
        &mut self,
        label: &'static str,
        values: &[T],
    ) -> Result<wgpu::Buffer> {
        let zero = [T::zeroed()];
        let b = self
            .context
            .create_storage(label, if values.is_empty() { &zero } else { values })?;
        Ok(self.keep(label, b))
    }
    fn output<T: Pod>(&mut self, label: &'static str, count: usize) -> Result<wgpu::Buffer> {
        let b = self.context.create_output::<T>(label, count.max(1))?;
        Ok(self.keep(label, b))
    }
    fn invocations(
        &mut self,
        entry: &'static str,
        buffers: &[(u32, &wgpu::Buffer)],
        count: usize,
    ) -> Result<()> {
        self.workgroups(entry, buffers, count.div_ceil(64))
    }
    fn workgroups(
        &mut self,
        entry: &'static str,
        buffers: &[(u32, &wgpu::Buffer)],
        count: usize,
    ) -> Result<()> {
        if count != 0 {
            self.steps.push(Step::new(
                self.context,
                entry,
                buffers,
                linear_workgroups_2d(u32n(count)?),
            )?);
        }
        Ok(())
    }
    fn gather(
        &mut self,
        routes: &[Vec<u32>],
        count: usize,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        add: bool,
    ) -> Result<()> {
        let mut offsets = Vec::with_capacity(routes.len() + 1);
        let mut indices = Vec::new();
        offsets.push(0);
        for row in routes {
            if row.iter().any(|&i| i as usize >= count) {
                return Err(Error::InvalidInput(
                    "direct response incidence exceeds source".into(),
                ));
            }
            indices.extend_from_slice(row);
            offsets.push(u32n(indices.len())?);
        }
        let params = self.uniform(
            "direct response incidence parameters",
            &[u32n(routes.len())?, u32n(count)?, u32::from(add), 0],
        );
        let offsets = self.storage("direct response incidence offsets", &offsets)?;
        let indices = self.storage("direct response incidence indices", &indices)?;
        let status = self.status.clone();
        self.workgroups(
            "gxtb_response_incidence_main",
            &[
                (0, &params),
                (1, &offsets),
                (2, &indices),
                (3, input),
                (4, output),
                (5, &status),
            ],
            routes.len(),
        )
    }
    fn finish(self) -> PhysicalResponse {
        let storage_bytes = self.buffers.iter().map(wgpu::Buffer::size).sum();
        if std::env::var_os("CTB_RESPONSE_STORAGE_BREAKDOWN").is_some() {
            let mut labels = self.buffer_bytes_by_label.iter().collect::<Vec<_>>();
            labels.sort_unstable_by_key(|(_, bytes)| std::cmp::Reverse(**bytes));
            for (label, bytes) in labels.into_iter().take(32) {
                eprintln!("RESPONSE_STORAGE label={label:?} bytes={bytes}");
            }
            eprintln!("RESPONSE_STORAGE total_bytes={storage_bytes}");
        }
        PhysicalResponse {
            status: self.status,
            storage_bytes,
            steps: self.steps,
            #[cfg(test)]
            stress_stages: Vec::new(),
            descriptor_primal_steps: 0..0,
            descriptor_primal_ready: false,
            _buffers: self.buffers,
        }
    }
}
fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .filter(|&n| n <= u32::MAX as usize)
        .ok_or_else(|| Error::InvalidInput("direct response extent overflow".into()))
}
fn u32n(n: usize) -> Result<u32> {
    to_u32(n, "direct response extent")
}
fn route_pair(
    routes: &mut [Vec<u32>],
    rows: Rows,
    atoms: [u32; 4],
    base: usize,
    pre: bool,
    sigma: bool,
) {
    let gradient = if pre {
        rows.pre_gradient
    } else {
        rows.post_gradient
    };
    let cn = if pre { rows.pre_cn } else { rows.post_cn };
    for endpoint in 0..atoms[3] as usize {
        let atom = atoms[endpoint] as usize;
        for axis in 0..3 {
            routes[gradient + 3 * atom + axis].push((base + 4 * endpoint + axis) as u32);
        }
        routes[cn + atom].push((base + 24 + endpoint) as u32);
    }
    if sigma {
        for a in 0..3 {
            for b in 0..3 {
                routes[rows.post_sigma + 3 * a + b].push((base + 12 + 4 * a + b) as u32);
            }
        }
    }
}
fn integer_image(inverse: &Matrix3<f64>, translation: [f64; 3]) -> Result<[i32; 4]> {
    let v = inverse * Vector3::from(translation);
    let mut image = [0; 4];
    for axis in 0..3 {
        let rounded = v[axis].round();
        if !v[axis].is_finite()
            || (v[axis] - rounded).abs() > 2.0e-4
            || rounded < f64::from(i32::MIN)
            || rounded > f64::from(i32::MAX)
        {
            return Err(Error::InvalidInput(
                "response translation is not an integer cell image".into(),
            ));
        }
        image[axis] = rounded as i32;
    }
    Ok(image)
}
fn within(structure: &Structure, i: usize, j: usize, image: [i32; 4], cutoff: f64) -> bool {
    let lattice = &structure
        .lattice
        .as_ref()
        .expect("validated lattice")
        .vectors;
    let r = structure.positions[i]
        - structure.positions[j]
        - lattice * Vector3::new(image[0] as f64, image[1] as f64, image[2] as f64);
    let r2 = r.norm_squared();
    r2 >= 1.0e-12 && r2 <= cutoff * cutoff
}
struct EwaldImages {
    images: Vec<[i32; 4]>,
    pairs: Vec<[u32; 2]>,
    ewald: [u32; 4],
}
impl EwaldImages {
    fn new(
        cell: &Matrix3<f64>,
        direct: &[[f32; 4]],
        reciprocal: &[[f32; 4]],
        ws: &[[f32; 4]],
        offsets: &[u32],
        indices: &[u32],
    ) -> Result<Self> {
        let inverse = cell
            .try_inverse()
            .ok_or_else(|| Error::InvalidInput("singular Ewald cell".into()))?;
        let reciprocal_inverse = cell.transpose() / (2.0 * std::f64::consts::PI);
        let pack = |v: [f32; 4], inv: &Matrix3<f64>| {
            integer_image(inv, [v[0] as f64, v[1] as f64, v[2] as f64])
        };
        let mut images = direct
            .iter()
            .map(|&v| pack(v, &inverse))
            .collect::<Result<Vec<_>>>()?;
        let reciprocal_base = images.len();
        images.extend(
            reciprocal
                .iter()
                .map(|&v| pack(v, &reciprocal_inverse))
                .collect::<Result<Vec<_>>>()?,
        );
        let ws = ws
            .iter()
            .map(|&v| pack(v, &inverse))
            .collect::<Result<Vec<_>>>()?;
        let mut pairs = Vec::with_capacity(offsets.len().saturating_sub(1));
        for range in offsets.windows(2) {
            let begin = images.len();
            for &index in indices
                .get(range[0] as usize..range[1] as usize)
                .ok_or_else(|| Error::InvalidInput("invalid Ewald pair range".into()))?
            {
                images.push(
                    *ws.get(index as usize)
                        .ok_or_else(|| Error::InvalidInput("invalid Ewald WS image".into()))?,
                );
            }
            pairs.push([u32n(begin)?, u32n(images.len() - begin)?]);
        }
        Ok(Self {
            images,
            pairs,
            ewald: [
                0,
                u32n(direct.len())?,
                u32n(reciprocal_base)?,
                u32n(reciprocal.len())?,
            ],
        })
    }
}
