//! Production direct WGSL nuclear-response graph.
//!
//! Static host lowering contains only integer topology and immutable model/scalar
//! parameters. Accepted q/qsh/multipoles and all geometry derivatives stay on device.
use super::gxtb_resident_response::{ResidentSources, Step};
use super::*;
use crate::disp::d4::GxtbD4SRevResidentF32;
use crate::xtb::gxtb;
use mctc::io::Structure;
use nalgebra::Vector3;

const RESPONSE_SCALARS: usize = 32;
const H0_RESPONSE_SCALARS: usize = 40;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GeometryParamsGpu {
    counts: [u32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GeometryAtomGpu {
    position: [f32; 4],
    descriptor: [f32; 4],
    coefficients: [f32; 4],
    adjoint: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GeometryTaskGpu {
    atoms: [u32; 4],
    image_j: [i32; 4],
    image_k: [i32; 4],
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    p3: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StaticAtomGpu {
    position_internal: [f32; 4],
    rep0: [f32; 4],
    rep1: [f32; 4],
    d4_charge: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StaticShellGpu {
    owner: [u32; 4],
    charge: [f32; 4],
    hardness: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TbParamsGpu {
    counts: [u32; 4],
    ewald: [u32; 4],
    tb3: [u32; 4],
    values: [f32; 4],
    switches: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TbShellGpu {
    owner: [u32; 4],
    charge: [f32; 4],
    hardness: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AesParamsGpu {
    counts: [u32; 4],
    ewald: [u32; 4],
    damping: [f32; 4],
    weights: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AesMomentGpu {
    dipole: [f32; 4],
    q0: [f32; 4],
    q1: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AesTaskGpu {
    atom_ws: [u32; 4],
    parameters: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct D4FactorParamsGpu {
    counts: [u32; 4],
    bases: [u32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct D4SpeciesGpu {
    ref_info: [u32; 4],
    charge: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StatePackParamsGpu {
    counts: [u32; 4],
    offsets: [u32; 4],
}

fn u32_len(value: usize, label: &str) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| Error::InvalidInput(format!("{label} exceeds u32")))
}
fn dispatch_1d(count: usize) -> Result<[u32; 3]> {
    if count == 0 {
        return Err(Error::InvalidInput("direct response dispatch cannot be empty".into()));
    }
    Ok([2, u32_len(count.div_ceil(128), "direct response dispatch")?, 1])
}
fn cell_columns(structure: &Structure) -> Result<[[f32; 4]; 3]> {
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("direct response requires lattice".into()))?;
    let mut out = [[0.0_f32; 4]; 3];
    for column in 0..3 {
        for row in 0..3 {
            out[column][row] = lattice.vectors[(row, column)] as f32;
        }
    }
    if out.iter().flatten().all(|x| x.is_finite()) {
        Ok(out)
    } else {
        Err(Error::InvalidInput("direct response lattice exceeds finite f32 range".into()))
    }
}
fn cartesian_to_image(structure: &Structure, value: [f32; 4]) -> Result<[i32; 4]> {
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("direct response image requires lattice".into()))?;
    let inverse = lattice
        .vectors
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("direct response lattice is singular".into()))?;
    let p = inverse * Vector3::new(f64::from(value[0]), f64::from(value[1]), f64::from(value[2]));
    let mut out = [0i32; 4];
    for axis in 0..3 {
        let rounded = p[axis].round();
        if (p[axis] - rounded).abs() > 2.0e-4
            || rounded < f64::from(i32::MIN)
            || rounded > f64::from(i32::MAX)
        {
            return Err(Error::InvalidInput(
                "direct response Cartesian translation is not an integer lattice image".into(),
            ));
        }
        out[axis] = rounded as i32;
    }
    Ok(out)
}
fn state_translation_images(
    structure: &Structure,
    translations: ndarray::ArrayView2<'_, f64>,
) -> Result<Vec<[i32; 4]>> {
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput("direct response translations need three columns".into()));
    }
    let cell = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("direct response translations require lattice".into()))?
        .vectors;
    let inverse = cell
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("direct response lattice is singular".into()))?;
    translations
        .rows()
        .into_iter()
        .map(|row| {
            let p = inverse * Vector3::new(row[0], row[1], row[2]);
            let mut image = [0i32; 4];
            for axis in 0..3 {
                let rounded = p[axis].round();
                if (p[axis] - rounded).abs() > 2.0e-8 {
                    return Err(Error::InvalidInput(
                        "prepared translation is not an integer lattice image".into(),
                    ));
                }
                image[axis] = rounded as i32;
            }
            Ok(image)
        })
        .collect()
}

struct StatePackGraph {
    step: Step,
    pub repulsion_atoms: wgpu::Buffer,
    pub d4_atoms: wgpu::Buffer,
    pub tb_atoms: wgpu::Buffer,
    pub tb_shells: wgpu::Buffer,
    pub aes_atoms: wgpu::Buffer,
    pub aes_moments: wgpu::Buffer,
    pub status: wgpu::Buffer,
    _keep: Vec<wgpu::Buffer>,
}
impl StatePackGraph {
    #[allow(clippy::too_many_arguments)]
    fn new(
        context: &WebGpuContext,
        structure: &Structure,
        model: &crate::xtb::gxtb::Model,
        prepared: &crate::xtb::gxtb::PreparedSystem,
        d4: &GxtbD4SRevResidentF32,
        sources: &ResidentSources,
    ) -> Result<Self> {
        let nat = structure.natoms;
        let basis = &prepared.acp_basis;
        let nsh = basis.nsh;
        if nat == 0
            || d4.charge_parameters.len() != nat
            || d4.direct_atom_r4r2.len() != nat
            || prepared.state.coordination_numbers().internal().len() != nat
            || prepared.state.coordination_numbers().d4s_rev().len() != nat
        {
            return Err(Error::InvalidInput("direct state pack has inconsistent atom extents".into()));
        }
        let repulsion = model.repulsion();
        let mut static_atoms = Vec::with_capacity(nat);
        for atom in 0..nat {
            let z = model.atomic_numbers()[atom];
            let z0 = z.checked_sub(1).ok_or_else(|| Error::InvalidInput("invalid atomic number".into()))?;
            let position = structure.positions[atom];
            let aes_coefficient =
                crate::xtb::gxtb::multipole::electrostatics::gxtb_aes_dipole_scale_table_value(z)?;
            let value = StaticAtomGpu {
                position_internal: [
                    position.x as f32,
                    position.y as f32,
                    position.z as f32,
                    prepared.state.coordination_numbers().internal()[atom] as f32,
                ],
                rep0: [
                    repulsion.element.rep_alpha[z0] as f32,
                    repulsion.element.rep_cn[z0] as f32,
                    repulsion.element.rep_zeff[z0] as f32,
                    repulsion.element.rep_q[z0] as f32,
                ],
                rep1: [
                    0.0,
                    prepared.state.coordination_numbers().d4s_rev()[atom] as f32,
                    d4.direct_atom_r4r2[atom],
                    aes_coefficient as f32,
                ],
                d4_charge: d4.charge_parameters[atom],
            };
            if !bytemuck::bytes_of(&value)
                .chunks_exact(4)
                .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
                .all(|v| v.is_finite())
            {
                return Err(Error::InvalidInput("direct state-pack atom exceeds finite f32 range".into()));
            }
            static_atoms.push(value);
        }

        let runtime = model.shell_tb_runtime_from_pre_scf_state(structure, basis, &prepared.state)?;
        let cn = prepared.state.coordination_numbers().internal();
        let first = runtime.first_order();
        let second = runtime.second_order();
        let third = runtime.third_order();
        let mut static_shells = Vec::with_capacity(nsh);
        for shell in 0..nsh {
            let atom = basis.sh2at[shell];
            let local = shell - basis.ish_at[atom];
            let z = model.atomic_numbers()[atom];
            let root = (cn[atom] + 1.0e-12).sqrt();
            let shift = root - 1.0e-6;
            let mu = first.onsite_chemical_potential()[shell];
            let dmu = crate::xtb::gxtb::charge::gxtb_tb1_onsite_chemical_potential_cn_derivative(
                z, local, cn[atom],
            )
            .ok_or_else(|| Error::InvalidInput("missing direct TB1 CN derivative".into()))?;
            let mu_product = 2.0 * root * dmu;
            let mu0 = mu - mu_product * shift;
            let kmu = if mu0 == 0.0 { 0.0 } else { mu_product / mu0 };
            let hardness = second.shell_hardness()[[local, atom]];
            let dhardness =
                crate::xtb::gxtb::charge::required_gxtb_tb2_shell_hardness_cn_derivative(
                    z, local, cn[atom],
                )?;
            let hard_product = 2.0 * root * dhardness;
            let hard0 = hardness - hard_product * shift;
            let khard = if hard0 == 0.0 { 0.0 } else { hard_product / hard0 };
            static_shells.push(StaticShellGpu {
                owner: [u32_len(atom, "TB shell owner")?, 0, 0, 0],
                charge: [
                    0.0,
                    first.reference_shell_charge()[shell] as f32,
                    mu0 as f32,
                    kmu as f32,
                ],
                hardness: [
                    hard0 as f32,
                    khard as f32,
                    third.shell_hubbard_derivatives()[shell] as f32,
                    0.0,
                ],
            });
        }

        let params = context.create_uniform(
            "direct response state-pack parameters",
            &StatePackParamsGpu {
                counts: [u32_len(nat, "atom count")?, u32_len(nsh, "shell count")?, 0, 0],
                offsets: [
                    u32_len(sources.layout.atom_charge, "atom-charge offset")?,
                    u32_len(sources.layout.shell_charge, "shell-charge offset")?,
                    u32_len(sources.layout.dipole, "dipole offset")?,
                    u32_len(sources.layout.quadrupole, "quadrupole offset")?,
                ],
            },
        );
        let static_atoms = context.create_storage("direct response static atoms", &static_atoms)?;
        let static_shells = context.create_storage("direct response static shells", &static_shells)?;
        let repulsion_atoms = context.create_output::<GeometryAtomGpu>("direct repulsion atoms", nat)?;
        let d4_atoms = context.create_output::<GeometryAtomGpu>("direct D4 atoms", nat)?;
        let tb_atoms = context.create_output::<GeometryAtomGpu>("direct TB atoms", nat)?;
        let tb_shells = context.create_output::<TbShellGpu>("direct TB shells", nsh)?;
        let aes_atoms = context.create_output::<GeometryAtomGpu>("direct AES atoms", nat)?;
        let aes_moments = context.create_output::<AesMomentGpu>("direct AES moments", nat)?;
        let status = context.create_output::<u32>("direct state-pack status", 1)?;
        let step = Step::new(
            context,
            "gxtb_response_state_pack_main",
            &[
                (0, &params),
                (1, &sources.output),
                (2, &static_atoms),
                (3, &static_shells),
                (4, &repulsion_atoms),
                (5, &d4_atoms),
                (6, &tb_atoms),
                (7, &tb_shells),
                (8, &aes_atoms),
                (9, &aes_moments),
                (10, &status),
            ],
            dispatch_1d(nat.max(nsh))?,
        )?;
        Ok(Self {
            step,
            repulsion_atoms,
            d4_atoms,
            tb_atoms,
            tb_shells,
            aes_atoms,
            aes_moments,
            status,
            _keep: vec![params, static_atoms, static_shells],
        })
    }
    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.status, 0, None);
        self.step.encode(context, encoder);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IncidenceParamsGpu {
    counts: [u32; 4],
}

struct IncidenceGraph {
    step: Step,
    _keep: Vec<wgpu::Buffer>,
}
impl IncidenceGraph {
    fn new(
        context: &WebGpuContext,
        values: &wgpu::Buffer,
        scalar_count: usize,
        rows: &[Vec<u32>],
        output: &wgpu::Buffer,
        status: &wgpu::Buffer,
        accumulate: bool,
    ) -> Result<Self> {
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        let mut indices = Vec::new();
        offsets.push(0u32);
        for row in rows {
            indices.extend_from_slice(row);
            offsets.push(u32_len(indices.len(), "direct incidence index count")?);
        }
        let offsets = context.create_storage("direct response incidence offsets", &offsets)?;
        let indices = if indices.is_empty() {
            context.create_storage("direct response empty incidence", &[0u32])?
        } else {
            context.create_storage("direct response incidence indices", &indices)?
        };
        let params = context.create_uniform(
            "direct response incidence params",
            &IncidenceParamsGpu {
                counts: [
                    u32_len(rows.len(), "direct incidence row count")?,
                    u32_len(scalar_count, "direct incidence source count")?,
                    u32::from(accumulate),
                    0,
                ],
            },
        );
        let step = Step::new(
            context,
            "gxtb_response_incidence_main",
            &[(0, &params), (1, &offsets), (2, &indices), (3, values), (4, output), (5, status)],
            dispatch_1d(rows.len())?,
        )?;
        Ok(Self {
            step,
            _keep: vec![params, offsets, indices],
        })
    }
    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.step.encode(context, encoder);
    }
}

struct PairOwnerGraph {
    step: Step,
    output: wgpu::Buffer,
    status: wgpu::Buffer,
    tasks: Vec<GeometryTaskGpu>,
    _keep: Vec<wgpu::Buffer>,
}
impl PairOwnerGraph {
    fn new(
        context: &WebGpuContext,
        entry: &'static str,
        cell: [[f32; 4]; 3],
        atom_count: usize,
        atoms: &wgpu::Buffer,
        tasks: Vec<GeometryTaskGpu>,
        channel: u32,
        mode: u32,
    ) -> Result<Self> {
        let params = context.create_uniform(
            "direct geometry response params",
            &GeometryParamsGpu {
                counts: [
                    u32_len(tasks.len(), "geometry task count")?,
                    u32_len(atom_count, "geometry atom count")?,
                    channel,
                    mode,
                ],
                cell,
            },
        );
        let task_buffer = context.create_storage("direct geometry response tasks", &tasks)?;
        let output = context.create_output::<[f32; RESPONSE_SCALARS]>(
            "direct geometry response records",
            tasks.len(),
        )?;
        let status = context.create_output::<u32>("direct geometry response status", 1)?;
        let step = Step::new(
            context,
            entry,
            &[(0, &params), (1, atoms), (2, &task_buffer), (3, &output), (4, &status)],
            dispatch_1d(tasks.len())?,
        )?;
        Ok(Self {
            step,
            output,
            status,
            tasks,
            _keep: vec![params, task_buffer],
        })
    }
    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.status, 0, None);
        self.step.encode(context, encoder);
    }
}

fn lower_repulsion_tasks(
    model: &crate::xtb::gxtb::Model,
    prepared: &crate::xtb::gxtb::PreparedSystem,
    structure: &Structure,
) -> Result<Vec<GeometryTaskGpu>> {
    let images = state_translation_images(structure, prepared.state.translations())?;
    let repulsion = model.repulsion();
    let mut tasks = Vec::new();
    for i in 0..structure.natoms {
        for j in 0..=i {
            let pair =
                repulsion.parameters.pairs[[model.element_ids()[i], model.element_ids()[j]]];
            for &image in &images {
                tasks.push(GeometryTaskGpu {
                    atoms: [
                        u32_len(i, "repulsion atom")?,
                        u32_len(j, "repulsion atom")?,
                        0,
                        2,
                    ],
                    image_j: image,
                    image_k: [0; 4],
                    p0: [
                        pair.r_offset as f32,
                        pair.inverse.first_order as f32,
                        pair.inverse.scale as f32,
                        pair.inverse.second_order as f32,
                    ],
                    p1: [
                        pair.inverse.third_order as f32,
                        pair.inverse.fourth_order as f32,
                        pair.damping.primary_exponent as f32,
                        pair.damping.secondary_exponent as f32,
                    ],
                    p2: [
                        pair.damping.secondary_alpha_scale as f32,
                        pair.damping.secondary_weight as f32,
                        0.0,
                        0.0,
                    ],
                    p3: [repulsion.parameters.cutoff as f32, 0.0, 0.0, 0.0],
                });
            }
        }
    }
    if tasks.is_empty() {
        return Err(Error::InvalidInput("direct repulsion topology is empty".into()));
    }
    Ok(tasks)
}

fn pair_final_rows(tasks: &[GeometryTaskGpu], nat: usize, physical_sigma: bool) -> Vec<Vec<u32>> {
    let mut rows = vec![Vec::new(); 1 + 3 * nat + 9];
    for (record, task) in tasks.iter().enumerate() {
        let base = (record * RESPONSE_SCALARS) as u32;
        for endpoint in 0..2 {
            let atom = task.atoms[endpoint] as usize;
            let source_base = if endpoint == 0 { 0 } else { 4 };
            for axis in 0..3 {
                rows[1 + 3 * atom + axis].push(base + source_base + axis as u32);
                if !physical_sigma && atom < 3 {
                    rows[1 + 3 * nat + 3 * axis + atom]
                        .push(base + source_base + axis as u32);
                }
            }
        }
        if physical_sigma {
            for row in 0..3 {
                for col in 0..3 {
                    rows[1 + 3 * nat + 3 * row + col]
                        .push(base + 12 + (4 * row + col) as u32);
                }
            }
        }
    }
    rows
}

fn pair_endpoint_rows(
    tasks: &[GeometryTaskGpu],
    nat: usize,
    scalar_base: usize,
) -> Vec<Vec<u32>> {
    let mut rows = vec![Vec::new(); nat];
    for (record, task) in tasks.iter().enumerate() {
        let base = (record * RESPONSE_SCALARS + scalar_base) as u32;
        rows[task.atoms[0] as usize].push(base);
        rows[task.atoms[1] as usize].push(base + 1);
    }
    rows
}

fn reciprocal_to_image(structure: &Structure, value: [f32; 4]) -> Result<[i32; 4]> {
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("direct response reciprocal image requires lattice".into()))?
        .vectors;
    let scaled = lattice.transpose() / (2.0 * std::f64::consts::PI);
    let p = scaled * Vector3::new(f64::from(value[0]), f64::from(value[1]), f64::from(value[2]));
    let mut out = [0i32; 4];
    for axis in 0..3 {
        let rounded = p[axis].round();
        if (p[axis] - rounded).abs() > 2.0e-4
            || rounded < f64::from(i32::MIN)
            || rounded > f64::from(i32::MAX)
        {
            return Err(Error::InvalidInput(
                "direct response reciprocal translation is not an integer reciprocal image".into(),
            ));
        }
        out[axis] = rounded as i32;
    }
    Ok(out)
}

struct TbKindGraph {
    step: Step,
    output: wgpu::Buffer,
    status: wgpu::Buffer,
    tasks: Vec<[u32; 4]>,
    _keep: Vec<wgpu::Buffer>,
}
impl TbKindGraph {
    #[allow(clippy::too_many_arguments)]
    fn new(
        context: &WebGpuContext,
        entry: &'static str,
        params: TbParamsGpu,
        atoms: &wgpu::Buffer,
        shells: &wgpu::Buffer,
        images: &wgpu::Buffer,
        tasks: Vec<[u32; 4]>,
    ) -> Result<Self> {
        if tasks.is_empty() {
            return Err(Error::InvalidInput(format!("{entry} topology is empty")));
        }
        let mut params = params;
        params.counts[0] = u32_len(tasks.len(), "TB task count")?;
        let params = context.create_uniform("direct TB response params", &params);
        let task_buffer = context.create_storage("direct TB response tasks", &tasks)?;
        let output =
            context.create_output::<[f32; RESPONSE_SCALARS]>("direct TB response records", tasks.len())?;
        let status = context.create_output::<u32>("direct TB response status", 1)?;
        let step = Step::new(
            context,
            entry,
            &[
                (0, &params),
                (1, atoms),
                (2, shells),
                (3, &task_buffer),
                (4, images),
                (5, &output),
                (6, &status),
            ],
            dispatch_1d(tasks.len())?,
        )?;
        Ok(Self {
            step,
            output,
            status,
            tasks,
            _keep: vec![params, task_buffer],
        })
    }
    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.status, 0, None);
        self.step.encode(context, encoder);
    }
}

struct TbOwnerGraph {
    tb12: TbKindGraph,
    tb3: TbKindGraph,
    tb1: TbKindGraph,
    _images: wgpu::Buffer,
}
impl TbOwnerGraph {
    fn new(
        context: &WebGpuContext,
        structure: &Structure,
        prepared: &crate::xtb::gxtb::PreparedSystem,
        state: &StatePackGraph,
    ) -> Result<Self> {
        let basis = &prepared.acp_basis;
        let nat = structure.natoms;
        let geometry = crate::coulomb::shell::periodic_shell_coulomb_geometry_f32(structure)?;
        let mut images = Vec::new();
        let direct_offset = images.len();
        for &value in &geometry.direct_translations {
            images.push(cartesian_to_image(structure, value)?);
        }
        let direct_count = images.len() - direct_offset;
        let reciprocal_offset = images.len();
        for &value in &geometry.reciprocal_translations {
            images.push(reciprocal_to_image(structure, value)?);
        }
        let reciprocal_count = images.len() - reciprocal_offset;
        let tb3_offset = images.len();
        images.extend(state_translation_images(structure, prepared.state.translations())?);
        let tb3_count = images.len() - tb3_offset;

        let mut ws_ranges = vec![(0u32, 0u32); nat * nat];
        for i in 0..nat {
            for j in 0..nat {
                let first = images.len();
                let slot = i * nat + j;
                let begin = geometry.pair_offsets[slot] as usize;
                let end = geometry.pair_offsets[slot + 1] as usize;
                for &index in &geometry.image_indices[begin..end] {
                    images.push(cartesian_to_image(
                        structure,
                        geometry.ws_translations[index as usize],
                    )?);
                }
                ws_ranges[slot] = (
                    u32_len(first, "TB WS offset")?,
                    u32_len(images.len() - first, "TB WS count")?,
                );
            }
        }
        let image_buffer = context.create_storage("direct TB integer images", &images)?;
        let runtime = prepared
            .state
            .coordination_numbers()
            .internal();
        let expansion = crate::xtb::gxtb::charge::Expansion::from_gxtb_tables_with_translations(
            structure,
            basis,
            runtime,
            prepared.state.translations(),
        )?;
        let effective = expansion.second_order().effective_coulomb();
        let params = TbParamsGpu {
            counts: [
                0,
                u32_len(nat, "TB atom count")?,
                u32_len(basis.nsh, "TB shell count")?,
                u32_len(images.len(), "TB image count")?,
            ],
            ewald: [
                u32_len(direct_offset, "TB direct offset")?,
                u32_len(direct_count, "TB direct count")?,
                u32_len(reciprocal_offset, "TB reciprocal offset")?,
                u32_len(reciprocal_count, "TB reciprocal count")?,
            ],
            tb3: [
                u32_len(tb3_offset, "TB3 image offset")?,
                u32_len(tb3_count, "TB3 image count")?,
                0,
                0,
            ],
            values: [
                geometry.alpha,
                effective.charge.rcut as f32,
                effective.charge.hubbard_screening.unwrap_or(0.0) as f32,
                1.0e-12,
            ],
            switches: [
                crate::xtb::gxtb::charge::GXTB_TB1_DAMPING_STRENGTH as f32,
                crate::xtb::gxtb::charge::GXTB_TB1_CHARGE_OFFSET as f32,
                crate::xtb::gxtb::charge::GXTB_TB1_ERF_SCALE as f32,
                1.0e-6,
            ],
            cell: cell_columns(structure)?,
        };

        let mut tb12_tasks = Vec::new();
        for ish in 0..basis.nsh {
            let i = basis.sh2at[ish];
            for jsh in 0..=ish {
                let j = basis.sh2at[jsh];
                let (first, count) = ws_ranges[i * nat + j];
                tb12_tasks.push([u32_len(ish, "TB shell")?, u32_len(jsh, "TB shell")?, first, count]);
            }
        }
        let mut tb3_tasks = Vec::with_capacity(basis.nsh * basis.nsh);
        for ish in 0..basis.nsh {
            for jsh in 0..basis.nsh {
                tb3_tasks.push([
                    u32_len(ish, "TB3 shell")?,
                    u32_len(jsh, "TB3 shell")?,
                    0,
                    0,
                ]);
            }
        }
        let tb1_tasks = (0..basis.nsh)
            .map(|shell| Ok([u32_len(shell, "TB1 shell")?, u32_len(shell, "TB1 shell")?, 0, 0]))
            .collect::<Result<Vec<_>>>()?;
        let tb12 = TbKindGraph::new(
            context,
            "gxtb_response_tb12_main",
            params,
            &state.tb_atoms,
            &state.tb_shells,
            &image_buffer,
            tb12_tasks,
        )?;
        let tb3 = TbKindGraph::new(
            context,
            "gxtb_response_tb3_main",
            params,
            &state.tb_atoms,
            &state.tb_shells,
            &image_buffer,
            tb3_tasks,
        )?;
        let tb1 = TbKindGraph::new(
            context,
            "gxtb_response_tb1_onsite_main",
            params,
            &state.tb_atoms,
            &state.tb_shells,
            &image_buffer,
            tb1_tasks,
        )?;
        Ok(Self {
            tb12,
            tb3,
            tb1,
            _images: image_buffer,
        })
    }
    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.tb12.encode(context, encoder);
        self.tb3.encode(context, encoder);
        self.tb1.encode(context, encoder);
    }
}

fn tb_task_atoms(tasks: &[[u32; 4]], basis: &crate::basis::BasisSet) -> Vec<[usize; 2]> {
    tasks
        .iter()
        .map(|task| {
            [
                basis.sh2at[task[0] as usize],
                basis.sh2at[task[1] as usize],
            ]
        })
        .collect()
}
fn tb_final_rows(
    tasks: &[[u32; 4]],
    basis: &crate::basis::BasisSet,
    nat: usize,
) -> Vec<Vec<u32>> {
    let atoms = tb_task_atoms(tasks, basis);
    let mut rows = vec![Vec::new(); 1 + 3 * nat + 9];
    for (record, [i, j]) in atoms.into_iter().enumerate() {
        let base = (record * RESPONSE_SCALARS) as u32;
        for (endpoint, atom) in [i, j].into_iter().enumerate() {
            let source = if endpoint == 0 { 0 } else { 4 };
            for axis in 0..3 {
                rows[1 + 3 * atom + axis].push(base + source + axis as u32);
                if atom < 3 {
                    rows[1 + 3 * nat + 3 * axis + atom].push(base + source + axis as u32);
                }
            }
        }
    }
    rows
}
fn tb_cn_rows(tasks: &[[u32; 4]], basis: &crate::basis::BasisSet, nat: usize) -> Vec<Vec<u32>> {
    let mut rows = vec![Vec::new(); nat];
    for (record, task) in tasks.iter().enumerate() {
        let base = (record * RESPONSE_SCALARS + 24) as u32;
        rows[basis.sh2at[task[0] as usize]].push(base);
        rows[basis.sh2at[task[1] as usize]].push(base + 1);
    }
    rows
}

struct AesOwnerGraph {
    step: Step,
    output: wgpu::Buffer,
    status: wgpu::Buffer,
    tasks: Vec<AesTaskGpu>,
    _keep: Vec<wgpu::Buffer>,
}
impl AesOwnerGraph {
    fn new(
        context: &WebGpuContext,
        structure: &Structure,
        prepared: &crate::xtb::gxtb::PreparedSystem,
        state: &StatePackGraph,
    ) -> Result<Self> {
        let nat = structure.natoms;
        let geometry = crate::coulomb::multipole::periodic_multipole_geometry_f32(structure)?;
        let model =
            gxtb::multipole::electrostatics::Electrostatics::
                from_gxtb_tables_with_coordination_numbers(
                    structure,
                    prepared.state.coordination_numbers().internal(),
                )?;
        let damping = model.damping_parameters();
        let weights = model.fock_term_weights();
        let mut images = Vec::new();
        let direct_offset = images.len();
        for &value in &geometry.direct_translations {
            images.push(cartesian_to_image(structure, value)?);
        }
        let direct_count = images.len() - direct_offset;
        let reciprocal_offset = images.len();
        for &value in &geometry.reciprocal_translations {
            images.push(reciprocal_to_image(structure, value)?);
        }
        let reciprocal_count = images.len() - reciprocal_offset;

        let mut ranges = vec![(0u32, 0u32); nat * nat];
        for i in 0..nat {
            for j in 0..nat {
                let first = images.len();
                let slot = i * nat + j;
                let begin = geometry.pair_offsets[slot] as usize;
                let end = geometry.pair_offsets[slot + 1] as usize;
                for &index in &geometry.image_indices[begin..end] {
                    images.push(cartesian_to_image(
                        structure,
                        geometry.ws_translations[index as usize],
                    )?);
                }
                ranges[slot] = (
                    u32_len(first, "AES WS offset")?,
                    u32_len(images.len() - first, "AES WS count")?,
                );
            }
        }
        let mut tasks = Vec::new();
        for i in 0..nat {
            for j in 0..=i {
                let (first, count) = ranges[i * nat + j];
                tasks.push(AesTaskGpu {
                    atom_ws: [
                        u32_len(i, "AES atom")?,
                        u32_len(j, "AES atom")?,
                        first,
                        count,
                    ],
                    parameters: [
                        model.reference_distances()[[i, j]] as f32,
                        0.0,
                        0.0,
                        0.0,
                    ],
                });
            }
        }
        let params = context.create_uniform(
            "direct AES response params",
            &AesParamsGpu {
                counts: [
                    u32_len(tasks.len(), "AES task count")?,
                    u32_len(nat, "AES atom count")?,
                    u32_len(images.len(), "AES image count")?,
                    1, // maintained variational Cartesian/CN writer convention
                ],
                ewald: [
                    u32_len(direct_offset, "AES direct offset")?,
                    u32_len(direct_count, "AES direct count")?,
                    u32_len(reciprocal_offset, "AES reciprocal offset")?,
                    u32_len(reciprocal_count, "AES reciprocal count")?,
                ],
                damping: [
                    damping.k3 as f32,
                    damping.k5 as f32,
                    damping.k3s as f32,
                    damping.k5s as f32,
                ],
                weights: [
                    weights.charge_dipole as f32,
                    weights.dipole_dipole as f32,
                    weights.charge_quadrupole as f32,
                    geometry.alpha,
                ],
                cell: cell_columns(structure)?,
            },
        );
        let tasks_buffer = context.create_storage("direct AES topology", &tasks)?;
        let images = context.create_storage("direct AES integer images", &images)?;
        let output =
            context.create_output::<[f32; RESPONSE_SCALARS]>("direct AES response records", tasks.len())?;
        let status = context.create_output::<u32>("direct AES response status", 1)?;
        let step = Step::new(
            context,
            "gxtb_response_aes_main",
            &[
                (0, &params),
                (1, &state.aes_atoms),
                (2, &state.aes_moments),
                (3, &tasks_buffer),
                (4, &images),
                (5, &output),
                (6, &status),
            ],
            dispatch_1d(tasks.len())?,
        )?;
        Ok(Self {
            step,
            output,
            status,
            tasks,
            _keep: vec![params, tasks_buffer, images],
        })
    }
    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.status, 0, None);
        self.step.encode(context, encoder);
    }
}
fn aes_geometry_tasks(tasks: &[AesTaskGpu]) -> Vec<GeometryTaskGpu> {
    tasks.iter().map(|task| GeometryTaskGpu {
        atoms: [task.atom_ws[0], task.atom_ws[1], 0, 2],
        image_j: [0; 4],
        image_k: [0; 4],
        p0: [0.0; 4],
        p1: [0.0; 4],
        p2: [0.0; 4],
        p3: [0.0; 4],
    }).collect()
}

struct D4FactorGraph {
    weights_step: Step,
    c6_step: Step,
    factors: wgpu::Buffer,
    status: wgpu::Buffer,
    _keep: Vec<wgpu::Buffer>,
}
impl D4FactorGraph {
    fn new(context: &WebGpuContext, state: &StatePackGraph, d4: &GxtbD4SRevResidentF32) -> Result<Self> {
        let nat = d4.direct_atom_species.len();
        let nspecies = d4.direct_species.len();
        let mref = d4.direct_max_reference_count as usize;
        let nref = d4.direct_references.len();
        if nat == 0
            || nspecies == 0
            || mref == 0
            || nref == 0
            || d4.direct_species_charge.len() != nspecies
            || d4.direct_wf.len() != nspecies * nspecies
            || d4.direct_reference_c6.len() != nref * nref
        {
            return Err(Error::InvalidInput("direct D4 factor tables have inconsistent extents".into()));
        }
        let mut tables = Vec::with_capacity(4 * nref + nspecies * nspecies + nref * nref);
        let ref_base = 0usize;
        for record in &d4.direct_references {
            tables.extend_from_slice(record);
        }
        let wf_base = tables.len();
        tables.extend_from_slice(&d4.direct_wf);
        let c6_base = tables.len();
        tables.extend_from_slice(&d4.direct_reference_c6);
        let species = d4
            .direct_species
            .iter()
            .zip(&d4.direct_species_charge)
            .map(|(&ref_info, &charge)| D4SpeciesGpu { ref_info, charge })
            .collect::<Vec<_>>();
        let params = context.create_uniform(
            "direct D4 factor params",
            &D4FactorParamsGpu {
                counts: [
                    u32_len(nat, "D4 atom count")?,
                    u32_len(nspecies, "D4 species count")?,
                    u32_len(mref, "D4 maximum reference count")?,
                    u32_len(nref, "D4 reference count")?,
                ],
                bases: [
                    u32_len(ref_base, "D4 reference base")?,
                    u32_len(wf_base, "D4 wf base")?,
                    u32_len(c6_base, "D4 C6 base")?,
                    0,
                ],
            },
        );
        let atom_species = context.create_storage("direct D4 atom species", &d4.direct_atom_species)?;
        let species = context.create_storage("direct D4 species table", &species)?;
        let tables = context.create_storage("direct D4 reference tables", &tables)?;
        let weights = context.create_output::<[f32; 2]>(
            "direct D4 reference weights",
            nat.checked_mul(nspecies)
                .and_then(|v| v.checked_mul(mref))
                .ok_or_else(|| Error::InvalidInput("direct D4 weight extent overflows usize".into()))?,
        )?;
        let factors = context.create_output::<[f32; 4]>("direct D4 C6 factors", nat * nat)?;
        let status = context.create_output::<u32>("direct D4 factor status", 1)?;
        let bindings = [
            (0, &params),
            (1, &state.d4_atoms),
            (2, &atom_species),
            (3, &species),
            (4, &tables),
            (5, &weights),
            (6, &factors),
            (7, &status),
        ];
        let weights_step = Step::new(
            context,
            "gxtb_response_d4_weights_main",
            &bindings,
            dispatch_1d(nat * nspecies)?,
        )?;
        let c6_step = Step::new(
            context,
            "gxtb_response_d4_c6_main",
            &bindings,
            dispatch_1d(nat * nat)?,
        )?;
        Ok(Self {
            weights_step,
            c6_step,
            factors,
            status,
            _keep: vec![params, atom_species, species, tables, weights],
        })
    }
    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.status, 0, None);
        self.weights_step.encode(context, encoder);
        self.c6_step.encode(context, encoder);
    }
}

struct D4GeometryGraph {
    step: Step,
    output: wgpu::Buffer,
    status: wgpu::Buffer,
    tasks: Vec<GeometryTaskGpu>,
    _keep: Vec<wgpu::Buffer>,
}
impl D4GeometryGraph {
    #[allow(clippy::too_many_arguments)]
    fn new(
        context: &WebGpuContext,
        entry: &'static str,
        cell: [[f32; 4]; 3],
        nat: usize,
        atoms: &wgpu::Buffer,
        factors: &wgpu::Buffer,
        tasks: Vec<GeometryTaskGpu>,
        atm_mode: u32,
    ) -> Result<Self> {
        if tasks.is_empty() {
            return Err(Error::InvalidInput(format!("{entry} topology is empty")));
        }
        let params = context.create_uniform(
            "direct D4 geometry params",
            &GeometryParamsGpu {
                counts: [u32_len(tasks.len(), "D4 task count")?, u32_len(nat, "D4 atom count")?, 0, atm_mode],
                cell,
            },
        );
        let tasks_buffer = context.create_storage("direct D4 geometry tasks", &tasks)?;
        let output =
            context.create_output::<[f32; RESPONSE_SCALARS]>("direct D4 response records", tasks.len())?;
        let status = context.create_output::<u32>("direct D4 geometry status", 1)?;
        let step = Step::new(
            context,
            entry,
            &[
                (0, &params),
                (1, atoms),
                (2, &tasks_buffer),
                (3, &output),
                (4, &status),
                (5, factors),
                // Dense revD4 mode does not access compact reference tables.
                (6, factors),
            ],
            dispatch_1d(tasks.len())?,
        )?;
        Ok(Self {
            step,
            output,
            status,
            tasks,
            _keep: vec![params, tasks_buffer],
        })
    }
    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.status, 0, None);
        self.step.encode(context, encoder);
    }
}

struct D4OwnerGraph {
    factors: D4FactorGraph,
    pair: D4GeometryGraph,
    atm: D4GeometryGraph,
}
impl D4OwnerGraph {
    fn new(
        context: &WebGpuContext,
        structure: &Structure,
        state: &StatePackGraph,
        d4: &GxtbD4SRevResidentF32,
    ) -> Result<Self> {
        let nat = structure.natoms;
        let factors = D4FactorGraph::new(context, state, d4)?;
        let pair_images = crate::xtb::gxtb::model::gxtb_lattice_translations(
            structure,
            f64::from(d4.direct_cutoffs[0]),
        )?;
        let pair_images = state_translation_images(structure, pair_images.view())?;
        let atm_images = crate::xtb::gxtb::model::gxtb_lattice_translations(
            structure,
            f64::from(d4.direct_cutoffs[1]),
        )?;
        let atm_images = state_translation_images(structure, atm_images.view())?;
        let screened = u32::from(d4.direct_atm_damping[0] != 0.0 || d4.direct_atm_damping[1] != 0.0);
        let pair_common = |cutoff: f32, width: f32| {
            (
                d4.direct_pair_damping,
                d4.direct_atm_damping,
                [screened as f32, width, 0.0, 0.0],
                [cutoff, 0.0, 0.0, 0.0],
            )
        };
        let (p0, p1, p2, p3) = pair_common(d4.direct_cutoffs[0], d4.direct_cutoffs[2]);
        let mut pair_tasks = Vec::new();
        for i in 0..nat {
            for j in 0..=i {
                for &image in &pair_images {
                    pair_tasks.push(GeometryTaskGpu {
                        atoms: [u32_len(i, "D4 pair atom")?, u32_len(j, "D4 pair atom")?, 0, 2],
                        image_j: image,
                        image_k: [0; 4],
                        p0,
                        p1,
                        p2,
                        p3,
                    });
                }
            }
        }
        let (p0, p1, p2, p3) = pair_common(d4.direct_cutoffs[1], d4.direct_cutoffs[3]);
        let mut atm_tasks = Vec::new();
        for i in 0..nat {
            for j in 0..=i {
                for &image_j in &atm_images {
                    for k in 0..=j {
                        for &image_k in &atm_images {
                            atm_tasks.push(GeometryTaskGpu {
                                atoms: [
                                    u32_len(i, "D4 ATM atom")?,
                                    u32_len(j, "D4 ATM atom")?,
                                    u32_len(k, "D4 ATM atom")?,
                                    3,
                                ],
                                image_j,
                                image_k,
                                p0,
                                p1,
                                p2,
                                p3,
                            });
                        }
                    }
                }
            }
        }
        let pair = D4GeometryGraph::new(
            context,
            "gxtb_response_d4_pair_main",
            cell_columns(structure)?,
            nat,
            &state.d4_atoms,
            &factors.factors,
            pair_tasks,
            0,
        )?;
        let atm = D4GeometryGraph::new(
            context,
            "gxtb_response_d4_atm_main",
            cell_columns(structure)?,
            nat,
            &state.d4_atoms,
            &factors.factors,
            atm_tasks,
            0,
        )?;
        Ok(Self { factors, pair, atm })
    }
    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.factors.encode(context, encoder);
        self.pair.encode(context, encoder);
        self.atm.encode(context, encoder);
    }
}

fn d4_final_rows(tasks: &[GeometryTaskGpu], nat: usize) -> Vec<Vec<u32>> {
    let mut rows = vec![Vec::new(); 1 + 3 * nat + 9];
    for (record, task) in tasks.iter().enumerate() {
        let arity = task.atoms[3] as usize;
        let base = (record * RESPONSE_SCALARS) as u32;
        for endpoint in 0..arity {
            let atom = task.atoms[endpoint] as usize;
            let source = [0u32, 4, 8][endpoint];
            for axis in 0..3 {
                rows[1 + 3 * atom + axis].push(base + source + axis as u32);
                if atom < 3 {
                    rows[1 + 3 * nat + 3 * axis + atom].push(base + source + axis as u32);
                }
            }
        }
    }
    rows
}
fn d4_cn_rows(tasks: &[GeometryTaskGpu], nat: usize) -> Vec<Vec<u32>> {
    let mut rows = vec![Vec::new(); nat];
    for (record, task) in tasks.iter().enumerate() {
        let arity = task.atoms[3] as usize;
        let base = (record * RESPONSE_SCALARS + 24) as u32;
        for endpoint in 0..arity {
            rows[task.atoms[endpoint] as usize].push(base + endpoint as u32);
        }
    }
    rows
}
