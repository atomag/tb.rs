//! WebGPU response kernels for g-xTB energies and derivatives.
//! Host work is limited to immutable tables, image membership and integer routing.
#[path = "gxtb_direct_anisotropy_response.rs"]
mod anisotropy_response;
#[path = "gxtb_direct_cn_response.rs"]
mod cn_response;
#[path = "gxtb_direct_d4_response.rs"]
mod d4_response;
#[path = "gxtb_finite_potential_response.rs"]
mod finite_potential_response;
pub(crate) use d4_response::PeriodicD4;
#[path = "gxtb_direct_descriptor_response.rs"]
mod descriptor_response;
#[path = "gxtb_direct_h0_response.rs"]
mod h0_response;
#[path = "gxtb_direct_endpoints.rs"]
mod endpoints;
#[cfg(test)]
pub(super) use endpoints::assert_molecular_windows;
#[path = "gxtb_direct_image_directory.rs"]
mod image_directory;
#[path = "gxtb_direct_acp_response.rs"]
mod acp_response;
#[path = "gxtb_direct_gamma_response.rs"]
mod gamma_response;
pub(crate) use gamma_response::PeriodicGamma;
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
    primal_status: Option<wgpu::Buffer>,
    _buffers: Vec<wgpu::Buffer>,
}
#[derive(Debug)]
pub(crate) struct PeriodicDescriptors {
    primal: descriptor_response::Descriptors,
    pub(crate) status: wgpu::Buffer,
    steps: Vec<Step>,
}

impl PeriodicDescriptors {
    pub(crate) fn new(context: &WebGpuContext, model: &Model, structure: &Structure,
        cn: &wgpu::Buffer, geometry: &wgpu::Buffer) -> Result<Self> {
        let cell = if structure.periodic == mctc::io::PeriodicBoundary::None {
            [[0.0; 4]; 3]
        } else {
            let lattice = &structure.lattice.as_ref().ok_or_else(|| Error::InvalidInput("missing descriptor cell".into()))?.vectors;
            std::array::from_fn(|col| [lattice[(0,col)] as f32,lattice[(1,col)] as f32,lattice[(2,col)] as f32,0.0])
        };
        let mut build = Recorder::new(context)?;
        let primal = descriptor_response::Descriptors::prepare(
            &mut build, model, structure, cell, cn, geometry,
        )?;
        Ok(Self { primal, status: build.status, steps: build.steps })
    }

    pub(crate) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        for step in &self.steps { step.encode(context, encoder); }
    }

    // Each finite basis record holds [q, CN, q, qeff] and [k0, k1, k2, k3].
    pub(crate) fn h0_atoms(&self) -> &wgpu::Buffer { &self.primal.basis_atoms[1] }
    pub(crate) fn normal_atoms(&self) -> &wgpu::Buffer { &self.primal.basis_atoms[0] }
    pub(crate) fn positions(&self) -> &wgpu::Buffer { &self.primal.positions }
    pub(crate) fn basis_cn(&self) -> &wgpu::Buffer { &self.primal.cn }
    // Four float4s per atom. EEQBC CN and charge occupy words 3 and 10.
    pub(crate) fn eeqbc_states(&self) -> &wgpu::Buffer { &self.primal.states }
    // The w lanes of the two position words hold the internal CN.
    pub(crate) fn geometry(&self) -> &wgpu::Buffer { &self.primal.geometry }
}

impl PhysicalResponse {
    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        mut encoder: wgpu::CommandEncoder,
    ) -> wgpu::CommandEncoder {
        if let Some(status) = &self.primal_status {
            encoder.copy_buffer_to_buffer(status, 0, &self.status, 0, 4);
        } else {
            encoder.clear_buffer(&self.status, 0, None);
        }
        // Native backends retain per-pass resources until a command buffer completes.
        // Bound that lifetime independently of the number of atom/image shell pairs.
        // Queue ordering carries all scratch dependencies; no intermediate map or wait occurs.
        for (encoded, step) in self.steps.iter().enumerate() {
            if encoded != 0 && encoded % 128 == 0 {
                context.submit(encoder.finish());
                encoder = context
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("bounded direct response continuation"),
                    });
            }
            step.encode(context, &mut encoder);
        }
        encoder
    }

    pub(super) fn new(
        context: &WebGpuContext,
        model: &Model,
        prepared: &PreparedSystem,
        structure: &Structure,
        dispersion: &ScfDispersion,
        sources: Sources,
        input: &wgpu::Buffer,
        rows: Rows,
        output: &wgpu::Buffer,
        final_output: &wgpu::Buffer,
        gamma_adjoint: Option<&wgpu::Buffer>,
        accuracy: f64,
        atom_state: &wgpu::Buffer,
        field: Option<&wgpu::Buffer>,
    ) -> Result<Self> {
        let nat = structure.natoms;
        let basis = &prepared.acp_basis;
        let geometry_sources = prepared.device_one_electron.as_ref()
            .and_then(|owner| owner.periodic_geometry.as_deref())
            .ok_or_else(|| Error::InvalidInput("resident force response requires the forward geometry".into()))?;
        if nat == 0
            || nat != rows.nat
            || nat != sources.nat
            || basis.nsh != sources.nsh
            || basis.nao() != sources.nao
            || model.atomic_numbers().len() != nat
            || structure.positions.len() != nat
            || dispersion.input().atom_count != nat
        {
            return Err(Error::InvalidInput(
                "direct response geometry/source layout mismatch".into(),
            ));
        }
        let d4 = match (structure.periodic, dispersion) {
            (mctc::io::PeriodicBoundary::None, ScfDispersion::Finite { .. })
                if geometry_sources.finite_ranges.is_some() && geometry_sources.gamma.is_none()
                    && geometry_sources.descriptor_images.count == 1 && gamma_adjoint.is_none() =>
            {
                // The D4 pair, ATM and CN passes own a separate contiguous
                // gradient and strain vector. Share their sticky status with
                // every later physical pass, including the final reduction.
                let d4 = dispersion.finite_response(context, atom_state, 0)?;
                if d4.rows != rows.final_len() - 1 || d4.output.size() < (d4.rows * 8) as u64 {
                    return Err(Error::InvalidInput("invalid finite D4 response layout".into()));
                }
                let mut build = Recorder::with_status(context, d4.status);
                build.steps = d4.steps;
                let d4_rows = build.keep("finite D4 response rows", d4.output);
                let images = &geometry_sources.descriptor_images.indices;
                let cell = [[0.0; 4]; 3];
                let positions = finite_potential_response::append(
                    &mut build, model, prepared, structure, geometry_sources, sources, input, rows, output,
                )?;
                let scratch = h0_response::append(&mut build, structure, prepared, geometry_sources,
                    accuracy, sources, input, rows, output, cell)?;
                acp_response::append(&mut build, structure, prepared, &geometry_sources.acp,
                    sources, input, rows, output, cell, &scratch)?;
                cn_response::append_finite(&mut build, structure, images, &positions, rows, output)?;
                anisotropy_response::append(&mut build, geometry_sources, rows, output)?;
                geometry_sources.descriptors.primal.reverse(
                    &mut build, structure, images, &positions, cell, rows, output,
                )?;
                let layout = build.uniform("finite final response rows", &[
                    u32n(rows.pre_gradient)?, u32n(rows.post_gradient)?, u32n(rows.post_sigma)?, 0,
                ]);
                let zero;
                let field = match field {
                    Some(buffer) => buffer,
                    None => {
                        zero = build.uniform("finite zero field", &[[0u32; 4], [u32n(nat)?, 0, 0, 0], [0; 4]]);
                        &zero
                    }
                };
                let status = build.status.clone();
                build.invocations("gxtb_finite_response_finish_main", &[
                    (0, field), (1, &positions), (2, atom_state),
                    (6, &layout), (7, output), (8, &d4_rows), (9, final_output), (10, &status),
                ], rows.final_len())?;
                let mut graph = build.finish();
                graph.primal_status = Some(geometry_sources.descriptors.status.clone());
                return Ok(graph);
            }
            (mctc::io::PeriodicBoundary::Bulk, ScfDispersion::Bulk(plan))
                if geometry_sources.finite_ranges.is_none() && field.is_none() && sources.nspin == 1
                    && prepared.state.coordination_numbers().internal().len() == nat => plan,
            _ => return Err(Error::InvalidInput("inconsistent resident response geometry or dispersion".into())),
        };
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
        let cn = prepared.state.coordination_numbers().internal();
        let mut shells = Vec::with_capacity(basis.nsh);
        use crate::xtb::gxtb::charge::*;
        use crate::xtb::gxtb_xtb_param_data as table;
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
        let static_atoms = &d4.static_atoms;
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
                (2, static_atoms),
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

        let images = &geometry_sources.descriptor_images;
        let records = build.output::<[f32;16]>("periodic repulsion atom response",nat)?;
        let [params,shifts,species,pairs]=&geometry_sources.repulsion_tables;
        build.workgroups("gxtb_periodic_repulsion_gradient_main",&[(0,params),(1,&geometry_sources.data),
            (2,shifts),(3,species),(4,pairs),(6,&status),(7,&rep_atoms),(8,&records)],nat)?;
        gather_atom_response(&mut build,rows,&records,output)?;
        #[cfg(test)]
        stress_stages.push(("repulsion", build.steps.len()));
        let geometry = crate::coulomb::shell::periodic_shell_coulomb_geometry_f32(structure)?;
        let mut topology = EwaldImages::new(
            &lattice,
            &geometry.direct_translations,
            &geometry.reciprocal_translations,
        )?;
        let tb3_start = topology.images.len();
        topology.images.resize(tb3_start + images.count, [0;4]);
        let ws = geometry_sources.coulomb_images()?;
        let ws_base=topology.images.len();
        let (image_buffer,image_count)=topology.buffer(&mut build,ws,nat)?;
        build.steps.push(images.pack(context,&image_buffer,tb3_start,true)?);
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
                    let [first,count]=if kind==0 {[u32n(ws_base+pair*ws.count)?,0]} else {[0,0]};
                    tasks.push([u32n(i)?, u32n(j)?, first, count]);
                }
            }
            let task_buffer = build.storage("direct TB shell tasks", &tasks)?;
            if kind==0 {topology.counts(&mut build,ws,&task_buffer,tasks.len(),4)?;}
            for first in (0..tasks.len()).step_by(TB_RECORD_BATCH) {
                let count = (tasks.len() - first).min(TB_RECORD_BATCH);
                let params = build.uniform(
                    "direct TB window parameters",
                    &TbParams {
                        counts: [
                            u32n(count)?,
                            u32n(nat)?,
                            u32n(basis.nsh)?,
                            u32n(image_count)?,
                        ],
                        ewald: topology.ewald,
                        tb3: [
                            u32n(tb3_start)?,
                            u32n(images.count)?,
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
        )?;
        let ws_base=topology.images.len();
        let (image_buffer,image_count)=topology.buffer(&mut build,ws,nat)?;
        let mut tasks = Vec::new();
        for i in 0..nat {
            for j in 0..=i {
                let first=u32n(ws_base+(i*nat+j)*ws.count)?;
                let count=0;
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
                    u32n(image_count)?,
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
        topology.counts(&mut build,ws,&task_buffer,tasks.len(),8)?;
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
        let higher_images = aes.moving_higher_rank_images(structure)?.into_iter()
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
        d4.append(&mut build,&d4_atoms,rows,output)?;
        #[cfg(test)]
        stress_stages.push(("d4", build.steps.len()));
        let descriptors = &geometry_sources.descriptors.primal;
        let scratch = h0_response::append(
            &mut build,
            structure,
            prepared,
            geometry_sources,
            accuracy,
            sources,
            input,
            rows,
            output,
            cell,
        )?;
        #[cfg(test)]
        stress_stages.push(("h0", build.steps.len()));
        acp_response::append(&mut build, structure, prepared, &geometry_sources.acp,
            sources, input, rows, output, cell, &scratch)?;
        #[cfg(test)]
        stress_stages.push(("acp", build.steps.len()));
        cn_response::append(
            &mut build, structure, &images.indices, &rep_atoms, &d4.domain, d4.cn_cutoff, cell, rows, output,
        )?;
        #[cfg(test)]
        stress_stages.push(("h0_cn", build.steps.len()));
        anisotropy_response::append(&mut build, geometry_sources, rows, output)?;
        #[cfg(test)]
        stress_stages.push(("anisotropy", build.steps.len()));
        descriptors.reverse(
            &mut build, structure, &images.indices, &rep_atoms, cell, rows, output,
        )?;
        if let Some(gamma)=geometry_sources.gamma.as_ref() {
            let adjoint=gamma_adjoint.ok_or_else(||Error::InvalidInput("fixed-radius response is missing its Gamma adjoint".into()))?;
            gamma.append(&mut build,adjoint,rows,output)?;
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
        graph.primal_status = Some(geometry_sources.descriptors.status.clone());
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
        Ok(Self::with_status(context, status))
    }
    fn with_status(context: &'a WebGpuContext, status: wgpu::Buffer) -> Self {
        let buffer_bytes_by_label = std::collections::BTreeMap::from([
            ("direct response status", status.size()),
        ]);
        Self {
            context,
            status: status.clone(),
            buffers: vec![status],
            steps: Vec::new(),
            buffer_bytes_by_label,
        }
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
            primal_status: None,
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
fn gather_atom_response(build:&mut Recorder<'_>, rows:Rows, records:&wgpu::Buffer, output:&wgpu::Buffer)->Result<()> {
        let mut routes=vec![Vec::new();rows.len];
        for atom in 0..rows.nat {
            routes[rows.post_cn+atom].push(u32n(16*atom+3)?);
            for axis in 0..3 {
                routes[rows.post_gradient+3*atom+axis].push(u32n(16*atom+axis)?);
                for col in 0..3 {
                    routes[rows.post_sigma+3*axis+col].push(u32n(16*atom+4+4*axis+col)?);
                }
            }
        }
        build.gather(&routes,product(16,rows.nat)?,records,output,true)
}
struct EwaldImages {
    images: Vec<[i32; 4]>,
    ewald: [u32; 4],
}
impl EwaldImages {
    fn buffer(&self,build:&mut Recorder<'_>,ws:&super::super::gxtb_periodic::CoulombImages,nat:usize)->Result<(wgpu::Buffer,usize)> {
        let base=self.images.len();
        let pairs=product(nat,nat)?;
        let extent=base.checked_add(product(pairs,ws.count)?).ok_or_else(||Error::InvalidInput("WS image extent overflow".into()))?;
        if extent as u64*16>u64::from(build.context.device.limits().max_storage_buffer_binding_size) {return Err(Error::InvalidInput("WS response images exceed device capacity".into()));}
        let images=build.output::<[i32;4]>("Coulomb response image windows",extent)?;
        build.context.write_buffer(&images,0,bytemuck::cast_slice(&self.images));
        let shape=build.uniform("Coulomb response window extent",&[u32n(pairs)?,u32n(ws.count)?,u32n(base)?,0]);
        build.invocations("gxtb_ws_images_main",&[(0,&shape),(3,&ws.membership),(5,&ws.indices),(6,&images)],pairs)?;
        Ok((images,extent))
    }
    fn counts(&self,build:&mut Recorder<'_>,ws:&super::super::gxtb_periodic::CoulombImages,tasks:&wgpu::Buffer,count:usize,stride:u32)->Result<()> {
        let shape=build.uniform("Coulomb task extent",&[u32n(self.images.len())?,u32n(ws.count)?,stride,0]);
        build.invocations("gxtb_ws_counts_main",&[(0,&shape),(3,&ws.membership),(7,tasks)],count)
    }
    fn new(
        cell: &Matrix3<f64>,
        direct: &[[f32; 4]],
        reciprocal: &[[f32; 4]],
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
        Ok(Self {
            images,
            ewald: [
                0,
                u32n(direct.len())?,
                u32n(reciprocal_base)?,
                u32n(reciprocal.len())?,
            ],
        })
    }
}
