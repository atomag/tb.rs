//! Geometry-static periodic lowering. SCF-dependent contractions stay on device.
#[cfg(test)]
#[path = "pbc_kernel_tests.rs"]
mod tests;
#[path = "gxtb_periodic_basis.rs"]
mod basis_plan;
pub(super) use basis_plan::PeriodicBasis;
use super::gxtb_resident_response::Step;
use super::gxtb_prepared::{integral_tiles::IntegralTiles, GxtbOneElectronResident};
use super::*;
use crate::error::{Error, Result};
use crate::xtb::gxtb::Model;
use crate::xtb::gxtb_xtb_param_data as xtb_table;
use mctc::io::PeriodicBoundary;
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PeriodicH0EhtShellGpu {
    level_cn: [f32; 4],
    polynomial: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PeriodicH0GroupGpu {
    shell_meta: [u32; 4],
    ao_meta: [u32; 4],
    atom_meta: [u32; 4],
    scales: [f32; 4],
}

struct PeriodicH0Inputs {
    eht_shells: Vec<PeriodicH0EhtShellGpu>,
    groups: Vec<PeriodicH0GroupGpu>,
    hscale_rows: Vec<[f32; 4]>,
}

struct PeriodicGeometryPacked {
    data: Vec<[f32; 4]>,
    image_count: usize,
}

struct PeriodicGeometryResident {
    membership: Step,
    data: wgpu::Buffer,
    ranges: wgpu::Buffer,
}

// Two float4 support records precede the status of the immutable basis and ACP templates.
const TEMPLATE_STATUS_OFFSET: u64 = 2 * size_of::<[f32; 4]>() as u64;

#[derive(Debug)]
struct FiniteTemplates {
    bounds: wgpu::Buffer,
    charge: f64,
}

pub(super) struct FiniteGeometryUpdate {
    geometry: Arc<PeriodicResponseGeometry>,
    data: Vec<[f32; 4]>,
}

impl FiniteGeometryUpdate {
    pub(super) fn commit(self, context: &WebGpuContext) {
        let geometry = &self.geometry;
        let templates = geometry.finite_templates.as_ref().expect("staged finite geometry");
        let mut encoder = context.device.create_command_encoder(&Default::default());
        // Restore template failures and discard errors from the previous coordinates.
        encoder.copy_buffer_to_buffer(
            &templates.bounds, TEMPLATE_STATUS_OFFSET, &geometry.descriptors.status, 0, 4,
        );
        geometry.encode(context, &mut encoder);
        let commands = encoder.finish();
        context.write_buffer(&geometry.data, 0, bytemuck::cast_slice(&self.data));
        context.submit(commands);
    }
}

#[derive(Debug)]
pub(super) struct PeriodicResponseGeometry {
    pub(super) data: wgpu::Buffer,
    pub(super) descriptors: super::gxtb_resident_response::PeriodicDescriptors,
    ws: Option<CoulombImages>,
    pub(super) gamma: Option<super::gxtb_resident_response::PeriodicGamma>,
    pub(super) repulsion: wgpu::Buffer,
    pub(super) descriptor_images: DescriptorImages,
    membership: Step,
    center: Option<Step>,
    coordination: Step,
    repulsion_step: Step,
    pub(super) repulsion_tables: [wgpu::Buffer;4],
    field: Step,
    pub(super) field_tables: [wgpu::Buffer;4],
    matrices: [Step;3],
    cell: Option<[[u32;4];13]>,
    pub(super) finite_ranges: Option<wgpu::Buffer>,
    finite_templates: Option<FiniteTemplates>,
    // Bulk trials replay this metric. Finite SCF owns its metric in the Fock graph.
    metric: std::sync::Mutex<Option<Arc<super::eigensolver::OverlapMetric>>>,

    pub(super) bases: [PeriodicBasis; 2],
    pub(super) acp: super::gxtb_acp_pipeline::PeriodicAcp,
}

#[derive(Debug)]
pub(super) struct DescriptorImages {
    pub(super) count: usize,
    pub(super) indices: wgpu::Buffer,
    shifts: wgpu::Buffer,
    select: Option<Step>,
}

impl DescriptorImages {
    fn new(context: &WebGpuContext, structure: &mctc::io::Structure, geometry: &wgpu::Buffer) -> Result<Self> {
        if structure.periodic == PeriodicBoundary::None {
            return Ok(Self {
                count: 1,
                indices: context.create_storage("central image", &[[0i32; 4]])?,
                shifts: context.create_storage("central translation", &[[0f32; 4]; 2])?,
                select: None,
            });
        }
        let cutoff = crate::xtb::gxtb::model::D4S_REV_CN_CUTOFF;
        let lattice = &structure.lattice.as_ref().ok_or_else(|| Error::InvalidInput("missing descriptor cell".into()))?.vectors;
        let images = crate::periodic_pair::lattice_images_for_structure_cutoff(structure, cutoff)?;
        let count = images.len();
        let atoms = to_u32(structure.natoms, "descriptor atoms")?;
        atoms.checked_mul(atoms).ok_or_else(|| Error::InvalidInput("descriptor atom pairs overflow".into()))?;
        let mut translations = Vec::with_capacity(2 * count);
        let mut indices = Vec::with_capacity(count);
        for index in images {
            let shift = lattice * nalgebra::Vector3::from(index.map(f64::from));
            append_twofold(&mut translations, [shift[0], shift[1], shift[2], 0.0])?;
            indices.push([index[0], index[1], index[2], 0]);
        }
        let translations = context.create_storage("descriptor translation candidates", &translations)?;
        let candidates = context.create_storage("descriptor lattice candidates", &indices)?;
        let indices = context.create_output::<[i32;4]>("descriptor selected lattice indices", count)?;
        let shifts = context.create_output::<[f32;4]>("descriptor selected translations", 2 * count)?;
        let extent = to_u32(count, "descriptor image count")?;
        let shape = context.create_uniform("descriptor image extent", &[atoms, extent, ((cutoff * cutoff) as f32).to_bits(), 0]);
        let select = Step::new(context, "gxtb_descriptor_images_main", &[(0,&shape),(1,geometry),(2,&translations),
            (3,&candidates),(4,&shifts),(5,&indices)], linear_workgroups_2d(extent))?;
        Ok(Self { count, indices, shifts, select: Some(select) })
    }

    pub(super) fn pack(&self, context:&WebGpuContext, target:&wgpu::Buffer, offset:usize, integer:bool) -> Result<Step> {
        let count = to_u32(self.count, "descriptor image count")?;
        let (source,stride) = if integer { (&self.indices,1) } else { (&self.shifts,2) };
        let shape = context.create_uniform("descriptor image slice", &[count,to_u32(offset,"descriptor image offset")?,stride,0]);
        Step::new(context,"gxtb_descriptor_image_copy_main",&[(0,&shape),(6,source),(7,target)],linear_workgroups_2d(count.div_ceil(64)))
    }
}

#[derive(Debug)]
pub(super) struct CoulombImages {
    step:Step,
    pub(super) count:usize,
    pub(super) indices:wgpu::Buffer,
    pub(super) membership:wgpu::Buffer,
}
impl CoulombImages {
    fn new(context:&WebGpuContext,structure:&mctc::io::Structure,geometry:&wgpu::Buffer,status:&wgpu::Buffer)->Result<Self> {
        let nat=structure.natoms;
        let images=crate::periodic_pair::lattice_images_for_structure_cutoff(structure,1e-8)?;
        let count=images.len();
        let mut shifts=Vec::new();
        let cell=&structure.lattice.as_ref().unwrap().vectors;
        for image in &images {
            let shift=cell*nalgebra::Vector3::from(image.map(f64::from));
            append_twofold(&mut shifts,[shift[0],shift[1],shift[2],0.0])?;
        }
        let indices=context.create_storage("Coulomb lattice indices",&images.iter().map(|v|[v[0],v[1],v[2],0]).collect::<Vec<_>>())?;
        let shifts=context.create_storage("Coulomb lattice translations",&shifts)?;
        let size=nat.checked_mul(nat).and_then(|pairs|pairs.checked_mul(count+1)).ok_or_else(||Error::InvalidInput("Coulomb image rows overflow".into()))?;
        if size as u64*4>u64::from(context.device.limits().max_storage_buffer_binding_size) {
            return Err(Error::InvalidInput("Coulomb image rows exceed the device binding limit".into()));
        }
        let membership=context.create_output::<u32>("Coulomb moving image membership",size)?;
        let shape=context.create_uniform("Coulomb image extent",&[to_u32(nat,"WS atoms")?,to_u32(count,"WS images")?,0,0]);
        let step=Step::new(context,"gxtb_ws_membership_main",&[(0,&shape),(1,geometry),(2,&shifts),(3,&membership),(4,status)],linear_workgroups_2d(to_u32((nat*nat).div_ceil(64),"WS groups")?))?;
        Ok(Self{step,count,indices,membership})
    }
}
pub(crate) struct PotentialPlanes {
    pub(crate) output:wgpu::Buffer,
    pub(crate) offsets:[u64;3],
    values:wgpu::Buffer,
    scalar:usize,
    steps:Vec<Step>,
}
#[derive(Debug)]
pub(super) struct PeriodicPotential {
    steps:Vec<Step>,
    source:wgpu::Buffer,
    target:wgpu::Buffer,
    offset:u64,
}
impl PeriodicPotential {
    pub(super) fn encode(&self,context:&WebGpuContext,encoder:&mut wgpu::CommandEncoder) {
        for step in &self.steps {step.encode(context,encoder);}
        encoder.copy_buffer_to_buffer(&self.source,0,&self.target,self.offset,self.source.size());
    }
}
pub(crate) struct PeriodicTrialIntegrals {
    geometry: Arc<PeriodicResponseGeometry>,
    coordinates: Step,
    pub(super) generation: wgpu::Buffer,
    pub(super) certificate: Option<Step>,
    metric: Arc<super::eigensolver::OverlapMetric>,
}
impl PeriodicTrialIntegrals {
    pub(crate) fn bind_certificate(&mut self, context:&WebGpuContext, packet:&crate::xtb::gxtb::ResidentNuclearGradient, failure:&wgpu::Buffer)->Result<()> {
        let rows=to_u32(packet.rows.size() as usize / 8,"gradient rows")?;
        let certificate=Step::new(context,"gxtb_trial_certificate_main",&[(1,&packet.rows),(2,failure),(5,&self.generation),(6,&packet.status),(7,&packet.generation)],
            linear_workgroups_2d(rows.div_ceil(64)))?;
        let mut encoder=context.device.create_command_encoder(&Default::default());
        certificate.encode(context,&mut encoder);
        context.submit(encoder.finish());
        self.certificate=Some(certificate);
        Ok(())
    }
    pub(super) fn status(&self)->&wgpu::Buffer { &self.geometry.descriptors.status }
    pub(crate) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.coordinates.encode(context,encoder);
        self.geometry.encode(context,encoder);
        self.metric.encode(context,encoder);
    }
}
impl GxtbOneElectronResident {
    /// Persistent status, normal atom descriptors, normal primitives and H0 primitives.
    /// Each primitive contains exponent high, coefficient high, exponent low and coefficient low.
    pub(crate) fn finite_basis_handoff(&self) -> Result<[(&wgpu::Buffer, u64); 4]> {
        let geometry = self.periodic_geometry.as_deref()
            .ok_or_else(|| Error::InvalidInput("missing resident one-electron geometry".into()))?;
        let descriptors = &geometry.descriptors;
        if geometry.finite_ranges.is_none() {
            return Err(Error::InvalidInput("basis handoff requires a finite geometry".into()));
        }
        let atoms = descriptors.normal_atoms();
        let [normal, h0] = &geometry.bases;
        Ok([
            (&descriptors.status, 4),
            (atoms, atoms.size()),
            (&normal.forward, normal.forward.size()),
            (&h0.forward, h0.forward.size()),
        ])
    }

    pub(crate) fn bind_trial_integrals(&self, context:&WebGpuContext, trial:&wgpu::Buffer,
        failure:&wgpu::Buffer) -> Result<PeriodicTrialIntegrals> {
        let geometry=self.periodic_geometry.as_ref().ok_or_else(||Error::InvalidInput("trial integrals require a bulk cell".into()))?;
        if self.integral_tiles.is_some() {
            return Err(Error::InvalidInput("moving atoms cannot reuse geometry-screened integral tiles".into()));
        }
        let mut shape = geometry.cell.ok_or_else(|| Error::InvalidInput("trial integrals require a bulk cell".into()))?;
        let nat=shape[0][0];
        let component_bytes = 24 * u64::from(nat);
        let stride = if trial.size() == component_bytes { 1 } else { 2 };
        if trial.size()!=component_bytes*u64::from(stride) || failure.size()!=4 ||
            ![trial,failure].iter().all(|buffer|buffer.usage().contains(wgpu::BufferUsages::STORAGE)) {
            return Err(Error::InvalidInput("invalid trial coordinate layout or failure flag".into()));
        }
        shape[0][1] = stride;
        let cell=context.create_uniform("trial integral cell",&shape);
        let generation=context.create_output::<u32>("trial geometry generation",1)?;
        let coordinates=Step::new(context,"gxtb_periodic_trial_main",&[(0,&cell),(1,trial),(2,failure),
            (3,&geometry.data),(4,&geometry.descriptors.status),(5,&generation)],linear_workgroups_2d(div_ceil(nat,64)))?;
        let metric=geometry.metric(context,&self.overlap,self.nao)?;
        Ok(PeriodicTrialIntegrals {geometry:geometry.clone(),coordinates,generation,certificate:None,metric})
    }
}
impl PeriodicResponseGeometry {
    pub(super) fn coulomb_images(&self) -> Result<&CoulombImages> {
        self.ws.as_ref().ok_or_else(|| Error::InvalidInput(
            "periodic Coulomb images require a bulk cell".into(),
        ))
    }

    pub(super) fn metric(&self,context:&WebGpuContext,overlap:&wgpu::Buffer,nao:usize)->Result<Arc<super::eigensolver::OverlapMetric>> {
        let mut guard=self.metric.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(plan)=guard.as_ref() {return Ok(plan.clone());}
        let plan=Arc::new(context.overlap_metric(overlap,nao)?);
        context.submit_metric(&plan)?;
        *guard=Some(plan.clone());
        Ok(plan)
    }
    fn encode(&self, context:&WebGpuContext, encoder:&mut wgpu::CommandEncoder) {
        if let Some(center) = &self.center {
            center.encode(context, encoder);
        }
        self.membership.encode(context,encoder);
        if let Some(step) = &self.descriptor_images.select { step.encode(context,encoder); }
        self.coordination.encode(context,encoder);
        if let Some(ws) = &self.ws { ws.step.encode(context,encoder); }
        self.descriptors.encode(context,encoder);
        self.repulsion_step.encode(context,encoder);
        if let Some(plan)=&self.gamma {plan.encode(context,encoder); }
        for basis in &self.bases { basis.encode(context,encoder); }
        self.field.encode(context,encoder);
        for step in &self.matrices { step.encode(context,encoder); }
        self.acp.encode(context,&self.bases[0],encoder);
    }
}

fn periodic_atom_ao_start(basis: &crate::basis::BasisSet, atom: usize) -> Result<usize> {
    let shell = *basis.ish_at.get(atom).ok_or_else(|| {
        Error::InvalidInput(format!(
            "periodic basis is missing shell start for atom {atom}"
        ))
    })?;
    basis.iao_sh.get(shell).copied().ok_or_else(|| {
        Error::InvalidInput(format!(
            "periodic basis is missing AO start for atom {atom}"
        ))
    })
}

fn periodic_atom_ao_dimension(basis: &crate::basis::BasisSet, atom: usize) -> Result<usize> {
    let shell_start = *basis.ish_at.get(atom).ok_or_else(|| {
        Error::InvalidInput(format!(
            "periodic basis is missing shell start for atom {atom}"
        ))
    })?;
    let shell_count = *basis.nsh_at.get(atom).ok_or_else(|| {
        Error::InvalidInput(format!(
            "periodic basis is missing shell count for atom {atom}"
        ))
    })?;
    let mut dimension = 0usize;
    for shell in shell_start..shell_start + shell_count {
        dimension = dimension
            .checked_add(*basis.nao_sh.get(shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "periodic basis is missing AO count for shell {shell}"
                ))
            })?)
            .ok_or_else(|| {
                Error::InvalidInput("periodic atom AO dimension overflows usize".into())
            })?;
    }
    Ok(dimension)
}

// These constants depend only on the element and angular momentum.
// Keep the conventions in xtb/h0/parameters.rs for both matrix and response.
pub(super) const ANGULAR_SCALE: [[f32; 4]; 4] = {
    let mut rows = [[0.0; 4]; 4];
    let mut i = 0;
    while i < 4 {
        let mut j = 0;
        while j < 4 {
            let k = xtb_table::H0_KSHELL_GLOBAL;
            let factor = if (i == 2 && j == 3) || (i == 3 && j == 2) { 1.5 } else { 1.0 };
            rows[i][j] = (factor * (0.5 * (k[i] + k[j]))) as f32;
            j += 1;
        }
        i += 1;
    }
    rows
};

pub(super) static SHELL_CONSTANTS: [[[f32; 4]; 4]; xtb_table::MAX_ELEM] = {
    let mut rows = [[[0.0; 4]; 4]; xtb_table::MAX_ELEM];
    let mut z = 0;
    while z < rows.len() {
        let radius = match z + 1 {
            1 => 0.7615595574470001,
            9 => 0.9448629745,
            10 => 1.15273282889,
            _ => mctc::data::COVALENT_RADII_FULL[z] * (1.889_725_949 / 1.889_726_124_620_440_4),
        };
        let mut l = 0;
        while l < 4 {
            let a = xtb_table::H0_SHPOLY2_ATOM[z];
            let b = xtb_table::H0_SHPOLY2_GLOBAL[l];
            rows[z][l] = [radius as f32, 0.0, (2.0 * a * b) as f32, (0.0804696812 * a * b) as f32];
            l += 1;
        }
        z += 1;
    }
    rows
};

// The triangular vdW table uses one-based element numbers.
struct PairConstants {
    diatomic: [f32; 4],
    field: [f32; 4],
}
static PAIR_CONSTANTS: [PairConstants; crate::xtb::gxtb_param_data::MAX_ELEM_PAIR] = {
    use crate::xtb::gxtb_param_data::{MAX_ELEM_PAIR, VDW_RAD_PAIR};
    let mut pairs = [const { PairConstants { diatomic: [0.0; 4], field: [0.0; 4] } }; MAX_ELEM_PAIR];
    let mut i = 0;
    while i < xtb_table::MAX_ELEM {
        let mut j = 0;
        while j <= i {
            let index = i * (i + 1) / 2 + j;
            let mut channel = 0;
            while channel < 3 {
                let a = xtb_table::H0_DIAT_SCALE[i][channel];
                let b = xtb_table::H0_DIAT_SCALE[j][channel];
                if a != 0.0 && b != 0.0 {
                    pairs[index].diatomic[channel] = (2.0 / (1.0 / a + 1.0 / b)) as f32;
                }
                channel += 1;
            }
            let scale = xtb_table::H0_DIPOLE_SCALE[i] + xtb_table::H0_DIPOLE_SCALE[j];
            let radius = xtb_table::REP_RVDW_SCALE[i] + xtb_table::REP_RVDW_SCALE[j];
            pairs[index].field = [0.0, 0.0, (0.5 * scale) as f32, (VDW_RAD_PAIR[index] * 0.5 * radius) as f32];
            j += 1;
        }
        i += 1;
    }
    pairs
};

fn pair_constants(i: usize, j: usize) -> &'static PairConstants {
    let high = i.max(j);
    &PAIR_CONSTANTS[high * (high + 1) / 2 + i.min(j)]
}

fn periodic_h0_inputs_f32(
    structure: &mctc::io::Structure,
    basis: &crate::basis::BasisSet,
) -> Result<PeriodicH0Inputs> {
    use crate::xtb::h0::CoreHamiltonian;
    let nat = structure.natoms;
    let finite = structure.periodic == PeriodicBoundary::None;
    if nat == 0
        || (!finite && (structure.periodic != PeriodicBoundary::Bulk || structure.lattice.is_none()))
        || basis.atom_types.len() != nat
        || basis.nsh == 0
        || basis.sh2at.len() != basis.nsh
        || basis.iao_sh.len() != basis.nsh
        || basis.sh2type.len() != basis.nsh
        || basis.ish_at.len() != nat
        || basis.nsh_at.len() != nat
    {
        return Err(Error::InvalidInput(
            "invalid periodic H0 basis or geometry".into(),
        ));
    }
    let h0 = if finite { None } else { Some(CoreHamiltonian::new_gxtb(structure, basis)?) };
    let mut eht_shells = Vec::with_capacity(basis.nsh);

    for atom in 0..nat {
        let type_index = basis.atom_types[atom];
        let shell_start = basis.ish_at[atom];
        let shell_count = basis.nsh_at[atom];
        if shell_count == 0 || shell_count > 4 {
            return Err(Error::InvalidInput(format!(
                "periodic H0 atom {atom} has unsupported shell count {shell_count}"
            )));
        }
        for local_shell in 0..shell_count {
            let global_shell = shell_start + local_shell;
            if basis.sh2at[global_shell] != atom || basis.nao_sh[global_shell] != 2 * local_shell + 1 {
                return Err(Error::InvalidInput("noncontiguous periodic H0 shell layout".into()));
            }
            let Some(h0) = &h0 else {
                let z = usize::from(structure.elements[atom].atomic_number()) - 1;
                let [radius, p0, p1, p2] = SHELL_CONSTANTS[z][local_shell];
                let [base, base_lo] = packed_words(xtb_table::H0_SELFENERGY[z][local_shell]);
                let [cn, cn_lo] = packed_words(xtb_table::H0_CN_SHIFT[z][local_shell]);
                eht_shells.push(PeriodicH0EhtShellGpu {
                    level_cn: [base, cn, base_lo, radius],
                    polynomial: [p0, p1, p2, cn_lo],
                });
                continue;
            };
            let base_level = h0.selfenergy[[local_shell, type_index]];
            let cn_coefficient = h0.kcn[[local_shell, type_index]];
            let base_high = base_level as f32;
            let coefficient_high = cn_coefficient as f32;
            if !base_high.is_finite() || !coefficient_high.is_finite() {
                return Err(Error::InvalidInput("nonfinite periodic H0 level or CN coefficient".into()));
            }
            eht_shells.push(PeriodicH0EhtShellGpu {
                level_cn: [
                    base_high,
                    coefficient_high,
                    (base_level - f64::from(base_high)) as f32,
                    h0.rad[type_index] as f32,
                ],
                polynomial: [
                    h0.shpoly[[local_shell, type_index]] as f32,
                    h0.shpoly2[[local_shell, type_index]] as f32,
                    h0.shpoly4[[local_shell, type_index]] as f32,
                    (cn_coefficient - f64::from(coefficient_high)) as f32,
                ],
            });
        }
    }
    if eht_shells.len() != basis.nsh || !basis.intcut.is_finite() || basis.intcut <= 0.0 {
        return Err(Error::InvalidInput(
            "periodic H0 shell extent or integral cutoff disagrees".into(),
        ));
    }

    let nat_plus_one = nat
        .checked_add(1)
        .ok_or_else(|| Error::InvalidInput("periodic H0 atom count overflows usize".into()))?;
    let owner_count = nat
        .checked_mul(nat_plus_one)
        .and_then(|value| value.checked_div(2))
        .ok_or_else(|| Error::InvalidInput("periodic H0 owner count overflows usize".into()))?;
    let mut groups = Vec::with_capacity(owner_count);
    let mut hscale_rows = if finite { ANGULAR_SCALE.to_vec() } else { Vec::with_capacity(owner_count * 4) };
    for col_atom in 0..nat {
        for row_atom in 0..=col_atom {
            let row_shell_count = basis.nsh_at[row_atom];
            let col_shell_count = basis.nsh_at[col_atom];
            let row_type = basis.atom_types[row_atom];
            let col_type = basis.atom_types[col_atom];
            groups.push(PeriodicH0GroupGpu {
                shell_meta: [
                    to_u32(basis.ish_at[row_atom], "periodic H0 row shell start")?,
                    to_u32(row_shell_count, "periodic H0 row shell count")?,
                    to_u32(basis.ish_at[col_atom], "periodic H0 column shell start")?,
                    to_u32(col_shell_count, "periodic H0 column shell count")?,
                ],
                ao_meta: [
                    to_u32(
                        periodic_atom_ao_start(basis, row_atom)?,
                        "periodic H0 row AO start",
                    )?,
                    to_u32(
                        periodic_atom_ao_start(basis, col_atom)?,
                        "periodic H0 column AO start",
                    )?,
                    to_u32(
                        periodic_atom_ao_dimension(basis, row_atom)?,
                        "periodic H0 row AO dimension",
                    )?,
                    to_u32(
                        periodic_atom_ao_dimension(basis, col_atom)?,
                        "periodic H0 column AO dimension",
                    )?,
                ],
                atom_meta: [
                    to_u32(row_atom, "periodic H0 row atom")?,
                    to_u32(col_atom, "periodic H0 column atom")?,
                    u32::from(row_atom != col_atom),
                    if finite { to_u32(owner_count, "finite H0 range offset")? } else { 0 },
                ],
                scales: if let Some(h0) = &h0 { [
                    h0.ksig[[row_type, col_type]] as f32,
                    h0.kpi[[row_type, col_type]] as f32,
                    h0.kdel[[row_type, col_type]] as f32,
                    0.0,
                ] } else {
                    pair_constants(
                        usize::from(structure.elements[row_atom].atomic_number()) - 1,
                        usize::from(structure.elements[col_atom].atomic_number()) - 1,
                    ).diatomic
                },
            });
            let Some(h0) = &h0 else { continue };
            for local_row in 0..4 {
                let mut row = [0.0_f32; 4];
                if local_row < row_shell_count {
                    for local_col in 0..col_shell_count {
                        row[local_col] =
                            h0.hscale[[local_row, local_col, row_type, col_type]] as f32;
                    }
                }
                hscale_rows.push(row);
            }
        }
    }
    let expected_rows = if finite { 4 } else { owner_count * 4 };
    if groups.len() != owner_count || hscale_rows.len() != expected_rows {
        return Err(Error::InvalidInput(
            "periodic H0 compact owner tables have inconsistent extent".into(),
        ));
    }
    Ok(PeriodicH0Inputs {
        eht_shells,
        groups,
        hscale_rows,
    })
}

// Pack the rounded high word and its signed residual without host floating-point subtraction.
pub(super) fn packed_words(value: f64) -> [f32; 2] {
    let high = value as f32;
    [high, packing_residual(value, high) as f32]
}

fn packing_residual(value: f64, high: f32) -> f64 {
    let bits = value.to_bits();
    let exponent = (bits >> 52) & 0x7ff;
    if !high.is_normal() || exponent < 1023 - 126 {
        return 0.0;
    }
    let tail = bits & ((1 << 29) - 1);
    if tail == 0 {
        return 0.0;
    }
    let up = tail > (1 << 28) || (tail == (1 << 28) && bits & (1 << 29) != 0);
    let residual = if up { (1 << 29) - tail } else { tail };
    let shift = residual.leading_zeros() - 11;
    let sign = (bits & (1 << 63)) ^ (u64::from(up) << 63);
    let fraction = (residual << shift) & ((1 << 52) - 1);
    f64::from_bits(sign | ((exponent - u64::from(shift)) << 52) | fraction)
}

fn append_twofold(data: &mut Vec<[f32; 4]>, values: [f64; 4]) -> Result<()> {
    let high = values.map(|value| value as f32);
    if high.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidInput("nonfinite periodic geometry".into()));
    }
    data.push(high);
    data.push(values.map(|value| packed_words(value)[1]));
    Ok(())
}

pub(super) fn periodic_atom_data(structure: &mctc::io::Structure) -> Result<Vec<[f32; 4]>> {
    let nat = structure.natoms;
    if nat == 0 || nat != structure.positions.len() || nat != structure.elements.len() {
        return Err(Error::InvalidInput("inconsistent periodic atom state".into()));
    }
    let mut data = Vec::with_capacity(1 + 3 * nat);
    data.push([nat as f32, 0.0, 0.0, 0.0]);
    data.resize(1 + nat, [0.0; 4]);
    append_positions(&mut data, structure)?;
    Ok(data)
}

fn append_positions(data: &mut Vec<[f32; 4]>, structure: &mctc::io::Structure) -> Result<()> {
    for point in &structure.positions {
        append_twofold(data, [point.x, point.y, point.z, 0.0])?;
    }
    Ok(())
}

// The laboratory origin retains all three words after H1 replaces the tails.
fn finite_geometry_records(n: usize) -> usize {
    1 + n + 2 * n + 2 + 3
}

pub(super) fn finite_geometry_bytes(n: usize) -> u64 {
    (finite_geometry_records(n) * size_of::<[f32; 4]>()) as u64
}

// At a span of 2^20 Bohr, two 24-bit words retain at least 28 fractional
// bits. Enclose each axis in whole Bohr before the GPU subtracts atom zero.
// Reject saturated conversions because they can hide a large separation.
fn finite_coordinate_bounds(value: f64) -> Result<(i64, i64)> {
    let whole = value as i64;
    if !value.is_finite() || matches!(whole, i64::MIN | i64::MAX) {
        return Err(Error::InvalidInput("molecular coordinate outside the finite packing range".into()));
    }
    let integer = whole as f64;
    Ok((whole - i64::from(value < integer), whole + i64::from(value > integer)))
}

// A large laboratory translation can leave only one f32 word for a bond length.
// Use the H1 slots for the remaining bits until the GPU subtracts atom zero.
fn finite_atom_data(structure: &mctc::io::Structure) -> Result<Vec<[f32; 4]>> {
    let n = structure.natoms;
    if n == 0 || n != structure.positions.len() || n != structure.elements.len() {
        return Err(Error::InvalidInput("inconsistent finite atom state".into()));
    }
    let mut data = vec![[0.0; 4]; finite_geometry_records(n)];
    data[0][0] = n as f32;
    let mut bounds = [(i64::MAX, i64::MIN); 3];
    for (i, point) in structure.positions.iter().enumerate() {
        let slot = 1 + n + 2 * i;
        for axis in 0..3 {
            let (lower, upper) = finite_coordinate_bounds(point[axis])?;
            let (min, max) = &mut bounds[axis];
            *min = (*min).min(lower);
            *max = (*max).max(upper);
            if max.abs_diff(*min) > 1 << 20 {
                return Err(Error::InvalidInput(format!(
                    "molecular coordinate span on axis {axis} exceeds the 2^20 Bohr packing limit"
                )));
            }
            let high = point[axis] as f32;
            let residual = packing_residual(point[axis], high);
            let [low, tail] = packed_words(residual);
            data[slot][axis] = high;
            data[slot + 1][axis] = low;
            data[1 + i][axis] = tail;
        }
    }
    // Keep an immutable copy after the two central-image records. All lanes
    // can read the origin while lane zero overwrites its own coordinates.
    let origin = data.len() - 3;
    data.copy_within(1 + n..3 + n, origin);
    data[origin + 2] = data[1];
    Ok(data)
}

fn periodic_geometry_packed_f32(
    structure: &mctc::io::Structure,
    cutoff: f64,
) -> Result<PeriodicGeometryPacked> {
    let nat = structure.natoms;
    if nat == 0
        || structure.periodic != mctc::io::PeriodicBoundary::Bulk
        || structure.lattice.is_none()
        || !cutoff.is_finite()
        || cutoff <= 0.0
    {
        return Err(Error::InvalidInput(
            "invalid periodic resident geometry".into(),
        ));
    }
    let images = crate::periodic_pair::lattice_images_for_structure_cutoff(structure, cutoff)?;
    let image_count = images.len();
    let mut data = periodic_atom_data(structure)?;
    data.reserve(2 * images.len());
    for image in images {
        let pair = crate::periodic_pair::PeriodicPair {
            iat: 0,
            jat: 0,
            translation_index: 0,
            image,
            multiplicity: 1.0,
        };
        let [x, y, z] = pair.cartesian_translation(structure);
        append_twofold(&mut data, [x, y, z, 0.0])?;
    }
    Ok(PeriodicGeometryPacked { data, image_count })
}

fn periodic_tile_distances(structure: &mctc::io::Structure, cutoff: f64) -> Result<Vec<f64>> {
    let nat = structure.natoms;
    let pairs = crate::periodic_pair::PeriodicPairList::new(structure, cutoff)?;
    let mut minimum_distance_squared = vec![f64::INFINITY; nat * nat];
    for pair in pairs.pairs() {
        let shift = pair.cartesian_translation(structure);
        let a = structure.positions[pair.iat];
        let b = structure.positions[pair.jat];
        let r2 = (a.x - b.x - shift[0]).powi(2)
            + (a.y - b.y - shift[1]).powi(2)
            + (a.z - b.z - shift[2]).powi(2);
        let i = pair.iat * nat + pair.jat;
        minimum_distance_squared[i] = minimum_distance_squared[i].min(r2);
        minimum_distance_squared[pair.jat * nat + pair.iat] = minimum_distance_squared[i];
    }
    Ok(minimum_distance_squared)
}

impl WebGpuContext {
    /// The calculation validates atom order and retains the same model across replacement.
    /// Only commit may overwrite the active one-electron buffers.
    pub(crate) fn stage_finite_one_electron_update(
        &self,
        previous: &GxtbOneElectronResident,
        structure: &mctc::io::Structure,
    ) -> Result<GxtbOneElectronResident> {
        let nat = structure.natoms;
        let geometry = previous.periodic_geometry.as_ref()
            .ok_or_else(|| Error::InvalidInput("missing finite one-electron graph".into()))?;
        if structure.periodic != PeriodicBoundary::None || nat == 0
            || nat != structure.positions.len() || nat != structure.elements.len()
            || geometry.finite_templates.as_ref().is_none_or(|t| t.charge != structure.total_charge)
            || geometry.data.size() != finite_geometry_bytes(nat)
            || previous.integral_tiles.is_some()
        {
            return Err(Error::InvalidInput("incompatible finite one-electron update".into()));
        }
        let data = finite_atom_data(structure)?;
        let mut pool = self.prepared_geometry_buffers.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !pool.pending || pool.finite_update.is_some() {
            return Err(Error::InvalidInput("invalid finite geometry transaction".into()));
        }
        pool.finite_update = Some(FiniteGeometryUpdate { geometry: geometry.clone(), data });
        Ok(previous.clone())
    }

    fn finite_geometry_buffers(&self, structure: &mctc::io::Structure, bounds: &wgpu::Buffer)
        -> Result<PeriodicGeometryResident>
    {
        let nat = to_u32(structure.natoms, "finite atom count")?;
        let pairs = nat.checked_mul(nat)
            .ok_or_else(|| Error::InvalidInput("finite atom pair extent overflow".into()))?;
        let owners = (pairs + nat) / 2;
        let len = owners.checked_mul(4).and_then(|v| v.checked_add(1))
            .ok_or_else(|| Error::InvalidInput("finite image ranges overflow".into()))?;
        let packed = finite_atom_data(structure)?;
        let data = self.create_storage_mutable("finite fields, central image and origin", &packed)?;
        let ranges = self.create_output::<u32>("finite dual-basis ranges", len as usize)?;
        let params = self.create_uniform("finite membership dimensions", &[nat, owners, 0, 0, 0, 0, 0, 0]);
        let membership = Step::new(self, "gxtb_finite_image_membership_main",
            &[(6, &data), (9, &params), (10, &ranges), (11, bounds)],
            linear_workgroups_2d(div_ceil(pairs, 64)))?;
        Ok(PeriodicGeometryResident { data, ranges, membership })
    }

    fn finite_field(&self, model: &Model, shifts: &wgpu::Buffer, geometry: &wgpu::Buffer)
        -> Result<(Step, [wgpu::Buffer; 4])>
    {
        use crate::xtb::h0::{GXTB_H0_ANISOTROPY_CUTOFF, GXTB_H0_ANISOTROPY_STEEPNESS};
        const SQUARE: f32 = (GXTB_H0_ANISOTROPY_CUTOFF * GXTB_H0_ANISOTROPY_CUTOFF) as f32;
        let mut elements = Vec::new();
        let mut species = Vec::with_capacity(model.atomic_numbers().len());
        for &z in model.atomic_numbers() {
            let index = elements.iter().position(|&other| other == z - 1).unwrap_or_else(|| {
                elements.push(z - 1);
                elements.len() - 1
            });
            species.push(index as u32);
        }
        let mut pairs = Vec::with_capacity(elements.len() * elements.len());
        for &i in &elements {
            for &j in &elements {
                pairs.push(pair_constants(i, j).field);
            }
        }
        let atoms = to_u32(species.len(), "finite H1 atom count")?;
        let params = self.create_uniform("finite H1 parameters", &[
            atoms, 1, elements.len() as u32, 0, (GXTB_H0_ANISOTROPY_STEEPNESS as f32).to_bits(),
            SQUARE.to_bits(), (f64::EPSILON as f32).to_bits(), 0,
        ]);
        let species = self.create_storage("finite H1 species", &species)?;
        let pairs = self.create_storage("finite H1 constants", &pairs)?;
        let step = Step::new(self, "gxtb_periodic_h1_anisotropy_field_main",
            &[(0, &params), (1, &species), (3, &pairs), (4, shifts), (5, geometry)],
            linear_workgroups_2d(div_ceil(atoms, 64)))?;
        Ok((step, [params, species, pairs, shifts.clone()]))
    }

    fn periodic_coordination(&self, structure: &mctc::io::Structure,
        shifts: &wgpu::Buffer, image_count: u32, geometry: &wgpu::Buffer) -> Result<(wgpu::Buffer, Option<Step>, Step)> {
        let radii = structure.elements.iter().map(|element| {
            let number = usize::from(element.atomic_number());
            const RADII: [f32; xtb_table::MAX_ELEM] = {
                use crate::xtb::qvszp_ncoord_data::{AATOAU, COVALENT_RADII_ANGSTROM};
                let mut values = [0.0; xtb_table::MAX_ELEM];
                let mut i = 0;
                while i < values.len() {
                    values[i] = (COVALENT_RADII_ANGSTROM[i] * AATOAU) as f32;
                    i += 1;
                }
                values
            };
            let basis = *RADII.get(number.wrapping_sub(1))
                .ok_or_else(|| Error::InvalidInput("unknown q-vSZP coordination radius".into()))?;
            let internal = crate::xtb::gxtb_xtb_param_data::CN_RCOV[number-1];
            Ok([internal as f32, basis])
        }).collect::<Result<Vec<_>>>()?;
        let nat = to_u32(structure.natoms, "coordination atom count")?;
        let finite = structure.periodic == PeriodicBoundary::None;
        let radii = self.create_storage("periodic coordination radii", &radii)?;
        let output = self.create_output::<[f32; 2]>("periodic basis coordination", structure.natoms)?;
        let groups = linear_workgroups_2d(if finite { div_ceil(nat, 64) } else { nat });
        let stage = |mode| {
            let params = self.create_uniform("geometry coordination dimensions", &[nat, image_count, 0, mode]);
            Step::new(self, "gxtb_geometry_coordination_main",
                &[(0, &params), (1, &radii), (2, shifts), (3, geometry), (4, &output)], groups)
        };
        // Finish the in-place conversion before any pair reads either endpoint.
        let center = finite.then(|| stage(2)).transpose()?;
        let coordination = stage(u32::from(finite))?;
        Ok((output, center, coordination))
    }
    fn periodic_geometry_buffers(
        &self, structure: &mctc::io::Structure, cutoff: f64,
    ) -> Result<PeriodicGeometryResident> {
        let packed = periodic_geometry_packed_f32(structure, cutoff)?;
        let nat = structure.natoms;
        let groups = nat.checked_mul(nat).ok_or_else(|| Error::InvalidInput("periodic pair extent overflows".into()))?;
        let header = groups.checked_add(nat).ok_or_else(|| Error::InvalidInput("periodic image header overflows".into()))?;
        let words = packed.image_count.div_ceil(32);
        let len = (header / 2).checked_mul(words).and_then(|payload| header.checked_add(payload))
            .ok_or_else(|| Error::InvalidInput("periodic image membership overflows".into()))?;
        let extent = to_u32(len, "periodic image membership")?;
        if u64::from(extent) * 4 > self.device.limits().max_storage_buffer_binding_size as u64 {
            return Err(Error::InvalidInput("periodic image membership exceeds the device limit".into()));
        }
        let cutoff2 = cutoff * cutoff;
        let epsilon = crate::adjlist::AdjacencyList::epsilon_at(cutoff2);
        let split = |value: f64| {
            let high = value as f32;
            [high.to_bits(), ((value - f64::from(high)) as f32).to_bits()]
        };
        let [cutoff_hi, cutoff_lo] = split(cutoff2);
        let [tol_hi, tol_lo] = split(epsilon);
        let params = self.create_uniform("periodic membership extent and cutoffs", &[
            to_u32(nat, "periodic atoms")?, to_u32(packed.image_count, "periodic images")?,
            to_u32(words, "periodic words per pair")?, to_u32(header, "periodic range header")?,
            cutoff_hi, cutoff_lo, tol_hi, tol_lo,
        ]);
        let data = self.create_storage("periodic fields and images", &packed.data)?;
        let ranges = self.create_output::<u32>("periodic image membership", len)?;
        let membership=Step::new(self,"gxtb_periodic_image_membership_main",
            &[(6, &data), (9, &params), (10, &ranges)],
            linear_workgroups_2d(to_u32(groups, "periodic membership groups")?))?;
        Ok(PeriodicGeometryResident { data, ranges, membership })
    }
    /// Source: integral/multipole.rs and ref/tblite integral/multipole.f90.
    /// Only shell primitives and canonical atom/image metadata cross this boundary.
    /// The shared WGSL recurrence owns all dense overlap/multipole/H1 outputs.
    fn periodic_integrals_f32(
        &self,
        structure: &mctc::io::Structure,
        basis: &crate::basis::BasisSet,
        geometry: &PeriodicGeometryResident,
        orbitals: &PeriodicBasis,
    ) -> Result<(
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        Option<Arc<IntegralTiles>>,
        Step,
    )> {
        let nat = structure.natoms;
        let n = basis.nao();
        if nat == 0
            || n == 0
            || n > super::block_jacobi::MAX_BLOCK_JACOBI_N
            || (structure.periodic != PeriodicBoundary::None
                && (structure.periodic != PeriodicBoundary::Bulk || structure.lattice.is_none()))
            || basis.sh2at.len() != basis.nsh
            || basis.iao_sh.len() != basis.nsh
            || basis.sh2type.len() != basis.nsh
            || basis.ish_at.len() != nat
        {
            return Err(Error::InvalidInput(
                "invalid periodic resident integral geometry or extent".into(),
            ));
        }
        let mut starts = Vec::with_capacity(basis.nsh);
        let mut next_ao = 0usize;
        for shell in 0..basis.nsh {
            let atom = basis.sh2at[shell];
            if atom >= nat
                || shell < basis.ish_at[atom]
                || (shell > 0 && atom < basis.sh2at[shell - 1])
                || basis.iao_sh[shell] != next_ao
            {
                return Err(Error::InvalidInput(
                    "periodic integral shell ownership is not contiguous".into(),
                ));
            }
            starts.push(to_u32(next_ao, "periodic AO start")?);
            next_ao += basis.nao_sh[shell];
        }
        if next_ao != n || !basis.intcut.is_finite() || basis.intcut <= 0.0 {
            return Err(Error::InvalidInput(
                "periodic AO extent or integral cutoff disagrees".into(),
            ));
        }
        let shell_pairs = basis.nsh.checked_mul(basis.nsh).ok_or_else(|| {
            Error::InvalidInput("periodic shell-pair extent overflows usize".into())
        })?;
        let params = self.create_uniform(
            "periodic multipole parameters",
            &[
                to_u32(basis.nsh, "periodic shell count")?,
                to_u32(shell_pairs, "periodic shell pairs")?,
                (basis.intcut as f32).to_bits(),
                to_u32(n, "periodic AO count")?,
            ],
        );
        let integral_tiles = if structure.periodic == PeriodicBoundary::Bulk && IntegralTiles::consider(n) {
            let distances = periodic_tile_distances(structure, basis.realspace_cutoff(None))?;
            IntegralTiles::from_shells(
            n,
            &basis.iao_sh,
            &basis.nao_sh,
            &orbitals.minimum,
            basis.intcut,
                |r, c| distances[basis.sh2at[r] * nat + basis.sh2at[c]],
            )?.map(Arc::new)
        } else { None };
        let records = integral_tiles
            .as_ref()
            .map_or(n * n, |tiles| tiles.record_count);
        let starts = self.create_storage("periodic AO starts", &starts)?;
        let overlap = self.create_output::<f32>("device periodic overlap", n * n)?;
        let integrals = self.create_output::<[f32; 10]>("device periodic multipoles", records)?;
        let h1 = self.create_output::<f32>("device periodic H1", n * n)?;
        if let Some(tiles) = integral_tiles.as_ref() {
            self.write_buffer(&integrals, 0, bytemuck::cast_slice(&tiles.prefix()));
        }
        let step = Step::new(self, "gxtb_periodic_multipole_h1_main",
            &[
                (0, &params),
                (1, &orbitals.shells),
                (2, &orbitals.forward),
                (3, &starts),
                (5, &overlap),
                (6, &geometry.data),
                (7, &integrals),
                (8, &geometry.ranges),
                (9, &h1),
            ],
            linear_workgroups_2d(to_u32(shell_pairs, "periodic dispatch")?),
        )?;
        Ok((overlap, integrals, h1, integral_tiles, step))
    }

    fn periodic_h0_f32(
        &self,
        basis: &crate::basis::BasisSet,
        inputs: &PeriodicH0Inputs,
        orbitals: &PeriodicBasis,
        geometry: &PeriodicGeometryResident,
        dense_eht: &wgpu::Buffer,
    ) -> Result<Step> {
        let n = basis.nao();
        let owner_count = inputs.groups.len();
        if n == 0
            || inputs.eht_shells.len() != basis.nsh
            || owner_count == 0
            || inputs.hscale_rows.len() != (if inputs.groups[0].atom_meta[3] == 0 { owner_count * 4 } else { 4 })
            || !basis.intcut.is_finite()
            || basis.intcut <= 0.0
        {
            return Err(Error::InvalidInput(
                "periodic compact H0 inputs have inconsistent extent".into(),
            ));
        }
        let params = self.create_uniform(
            "periodic compact H0 parameters",
            &[
                to_u32(basis.nsh, "periodic H0 shell count")?,
                to_u32(owner_count, "periodic H0 owner count")?,
                (basis.intcut as f32).to_bits(),
                to_u32(n, "periodic H0 AO count")?,
            ],
        );
        let eht_shells = self.create_storage("periodic H0 EHT shells", &inputs.eht_shells)?;
        let groups = self.create_storage("periodic H0 owner metadata", &inputs.groups)?;
        let hscale_rows = self.create_storage("periodic H0 hscale rows", &inputs.hscale_rows)?;
        Step::new(self, "gxtb_periodic_h0_accumulate_main",
            &[
                (0, &params),
                (1, &orbitals.shells),
                (2, &orbitals.forward),
                (3, &eht_shells),
                (4, &groups),
                (5, &hscale_rows),
                (6, &geometry.data),
                (7, &geometry.ranges),
                (8, dense_eht),
            ],
            linear_workgroups_2d(to_u32(owner_count, "periodic H0 dispatch")?),
        )
    }

    pub(crate) fn read_finite_basis(
        &self,
        owner: &GxtbOneElectronResident,
        increments: &[f64],
        install: impl FnOnce(&[[f32; 8]], &[[f32; 4]], &[[f32; 4]], f64) -> Result<()>,
    ) -> Result<()> {
        let geometry = owner.periodic_geometry.as_deref()
            .ok_or_else(|| Error::InvalidInput("missing finite geometry".into()))?;
        let descriptors = &geometry.descriptors;
        let [status, atoms, normal, h0] = owner.finite_basis_handoff()?;
        let n = to_u32(increments.len(), "finite increment count")?;
        if n == 0 || normal.1 != h0.1 || normal.1 % 16 != 0
            || atoms.1 != 32 * u64::from(n)
        {
            return Err(Error::InvalidInput("invalid finite basis handoff layout".into()));
        }
        // Reverse can reuse all its scratch space before this request.
        let params = self.create_uniform("finite public dimensions", &[n, 0, 0, 0]);
        let words: Vec<_> = increments.iter().copied().map(packed_words).collect();
        let input = self.create_storage("finite increment constants", &words)?;
        let packet = self.create_output::<[f32; 2]>("finite public fields", 4 * increments.len() + 1)?;
        let pack = Step::new(self, "gxtb_finite_public_fields_main", &[
            (0, &params), (1, descriptors.geometry()), (2, descriptors.basis_cn()),
            (3, descriptors.eeqbc_states()), (4, atoms.0),
            (5, descriptors.h0_atoms()), (6, &input), (7, &packet),
        ], [1, 1, 1])?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        pack.encode(self, &mut encoder);
        let sources = [status, (&packet, packet.size()), normal, h0]
            .map(|(buffer, size)| (buffer, size as usize));
        self.begin_readback_many(encoder, &sources, "finite public basis")?.finish(|data| {
            let code = pod_slice_from_bytes::<u32>(data[0], 1, "finite basis status")?[0];
            if code != 0 {
                return Err(Error::Numerical(format!("finite basis preparation status {code}")));
            }
            let count = normal.1 as usize / 16;
            let (atoms, sum) = data[1].split_at(32 * increments.len());
            let total = pod_slice_from_bytes::<f32>(sum, 2, "finite increments")?;
            install(
                pod_slice_from_bytes(atoms, n as usize, "finite descriptors")?,
                pod_slice_from_bytes(data[2], count, "normal primitives")?,
                pod_slice_from_bytes(data[3], count, "H0 primitives")?,
                f64::from(total[0]) + f64::from(total[1]),
            )
        })
    }

    pub(crate) fn prepare_periodic_one_electron_f32(
        &self,
        model: &Model,
        structure: &mctc::io::Structure,
        h0_basis: &crate::basis::BasisSet,
        basis: &crate::basis::BasisSet,
    ) -> Result<GxtbOneElectronResident> {
        let n = basis.nao();
        if n == 0 || n > super::block_jacobi::MAX_BLOCK_JACOBI_N || h0_basis.nao() != n {
            return Err(Error::InvalidInput(
                "invalid periodic H0 or SCF AO extent".into(),
            ));
        }
        let finite = structure.periodic == PeriodicBoundary::None;
        if !finite && structure.periodic != PeriodicBoundary::Bulk {
            return Err(Error::InvalidInput("one-electron geometry requires a molecule or bulk cell".into()));
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let bounds = if finite {
            if structure.natoms > n || model.atomic_numbers().len() != structure.natoms
                || structure.elements.iter().zip(model.atomic_numbers()).any(|(e, &z)|
                    usize::from(e.atomic_number()) != z || !(1..=xtb_table::MAX_ELEM).contains(&z))
            {
                return Err(Error::InvalidInput("inconsistent finite one-electron topology".into()));
            }
            Some(self.create_output::<[f32; 4]>("finite integral bounds", 3)?)
        } else { None };
        let geometry = if let Some(bounds) = &bounds {
            self.finite_geometry_buffers(structure, bounds)?
        } else {
            self.periodic_geometry_buffers(structure, basis.realspace_cutoff(None))?
        };
        let descriptor_images = DescriptorImages::new(self, structure, &geometry.data)?;
        let shifts = descriptor_images.shifts.clone();
        let count = to_u32(descriptor_images.count, "periodic descriptor images")?;
        let (basis_cn, center, coordination) = self.periodic_coordination(structure, &shifts, count, &geometry.data)?;
        let descriptors = super::gxtb_resident_response::PeriodicDescriptors::new(
            self, model, structure, &basis_cn, &geometry.data)?;
        let (repulsion, repulsion_step, repulsion_tables) = self.periodic_repulsion(
            model, &geometry.data, &shifts, count, &descriptors.status, finite)?;
        let bases = if let Some(bounds) = &bounds {
            let (bases, init) = PeriodicBasis::finite(self, structure, basis, h0_basis,
                &descriptors, bounds, &repulsion_tables[0])?;
            init.encode(self, &mut encoder);
            bases
        } else {
            [
                PeriodicBasis::new(self, structure, basis, false, descriptors.normal_atoms(), &descriptors.status)?,
                PeriodicBasis::new(self, structure, h0_basis, true, descriptors.h0_atoms(), &descriptors.status)?,
            ]
        };
        const { assert!(crate::xtb::h0::GXTB_H0_ANISOTROPY_CUTOFF == crate::xtb::gxtb::model::D4S_REV_CN_CUTOFF) };
        let (field, field_tables) = if finite {
            self.finite_field(model, &shifts, &geometry.data)?
        } else {
            self.periodic_h1_anisotropy_field(structure, &shifts, count, &geometry.data)?
        };

        let h0_inputs = periodic_h0_inputs_f32(structure, h0_basis)?;
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("periodic Hamiltonian extent overflows usize".into())
        })?;
        let dense_eht = self.create_output::<f32>("periodic EHT Hamiltonian", square)?;
        let eht = self.periodic_h0_f32(h0_basis, &h0_inputs, &bases[1], &geometry, &dense_eht)?;

        let (overlap, integrals, h1, integral_tiles, multipole) =
            self.periodic_integrals_f32(structure, basis, &geometry, &bases[0])?;
        let params = self.create_uniform(
            "periodic Hamiltonian sum",
            &[0_u32, 0, 0, to_u32(n, "AO extent")?],
        );
        let sum = Step::new(self, "gxtb_periodic_h0_h1_sum_main",
            &[(0, &params), (9, &h1), (10, &dense_eht)],
            linear_workgroups_2d(div_ceil(to_u32(square, "Hamiltonian extent")?, 64)),
        )?;
        let acp = self.prepare_periodic_acp(structure, basis, &bases[0], &geometry.data,
            descriptors.positions(), &h1, &descriptors.status, &mut encoder)?;
        let finite_templates = bounds.map(|bounds| {
            encoder.copy_buffer_to_buffer(&descriptors.status, 0, &bounds, TEMPLATE_STATUS_OFFSET, 4);
            FiniteTemplates { bounds, charge: structure.total_charge }
        });
        let (cell, gamma, ws) = if finite {
            (None, None, None)
        } else {
            let lattice = &structure.lattice.as_ref().expect("validated bulk cell").vectors;
            let inverse = lattice.try_inverse()
                .ok_or_else(|| Error::InvalidInput("singular trial integral cell".into()))?;
            let mut cell = [[0u32; 4]; 13];
            cell[0][0] = to_u32(structure.natoms, "trial atoms")?;
            for (slot, matrix) in [&inverse, lattice].into_iter().enumerate() {
                for row in 0..3 {
                    for axis in 0..3 {
                        let value = matrix[(row, axis)];
                        let high = value as f32;
                        if !high.is_finite() {
                            return Err(Error::InvalidInput("invalid trial integral cell".into()));
                        }
                        cell[1 + 6 * slot + 2 * row][axis] = high.to_bits();
                        cell[2 + 6 * slot + 2 * row][axis] = ((value - f64::from(high)) as f32).to_bits();
                    }
                }
            }
            let gamma = model.exchange_truncation().map(|radii|
                super::gxtb_resident_response::PeriodicGamma::new(
                    self, structure, basis, radii, &geometry.data, &descriptors.status)).transpose()?;
            let ws = CoulombImages::new(self, structure, &geometry.data, &descriptors.status)?;
            (Some(cell), gamma, Some(ws))
        };
        let plan=PeriodicResponseGeometry {cell,gamma,ws,descriptor_images,metric:Default::default(),
            finite_templates, center,
            finite_ranges: finite.then(|| geometry.ranges.clone()),
            data:geometry.data, membership:geometry.membership, coordination, field, field_tables, matrices:[eht,multipole,sum],
            descriptors, repulsion, repulsion_step, repulsion_tables, bases, acp,
        };
        plan.encode(self,&mut encoder);
        self.submit(encoder.finish());
        Ok(GxtbOneElectronResident {
            nao: n,
            hamiltonian: h1,
            periodic_geometry: Some(Arc::new(plan)),
            overlap,
            integrals,
            integral_tiles,
        })
    }

    fn periodic_repulsion(&self, model: &Model, geometry: &wgpu::Buffer, shifts: &wgpu::Buffer,
        images: u32, status: &wgpu::Buffer, finite: bool) -> Result<(wgpu::Buffer, Step, [wgpu::Buffer;4])> {
        let nat = model.atomic_numbers().len();
        let table = &model.repulsion().element;
        let parameters = &model.repulsion().parameters;
        let types = parameters.pairs.ncols();
        if parameters.pairs.nrows() != types || model.element_ids().len() != nat {
            return Err(Error::InvalidInput("invalid periodic repulsion element layout".into()));
        }
        let mut atoms = Vec::with_capacity(nat);
        for (&number, &index) in model.atomic_numbers().iter().zip(model.element_ids()) {
            if index >= types || number == 0 || number > table.rep_alpha.len() || number > table.rep_cn.len() {
                return Err(Error::InvalidInput("invalid periodic repulsion species".into()));
            }
            atoms.push([to_u32(index,"repulsion element index")?, (table.rep_alpha[number-1] as f32).to_bits(),
                (table.rep_cn[number-1] as f32).to_bits(), 0]);
        }
        let mut pairs = Vec::with_capacity(parameters.pairs.len());
        for pair in parameters.pairs.iter() {
            let values = [pair.r_offset,pair.inverse.first_order,pair.inverse.scale,pair.inverse.second_order,
                pair.inverse.third_order,pair.inverse.fourth_order,pair.damping.primary_exponent,pair.damping.secondary_exponent,
                pair.damping.secondary_alpha_scale,pair.damping.secondary_weight,0.0,0.0].map(|v| v as f32);
            if values.iter().any(|v| !v.is_finite()) { return Err(Error::InvalidInput("nonfinite repulsion pair parameters".into())); }
            pairs.push(values);
        }
        let square = nat.checked_mul(nat).ok_or_else(|| Error::InvalidInput("repulsion matrix extent overflow".into()))?;
        let cutoff = if finite { parameters.cutoff } else { parameters.cutoff.powi(2) };
        let [high, low] = packed_words(cutoff);
        if !high.is_finite() || parameters.cutoff <= 0.0 {return Err(Error::InvalidInput("invalid periodic repulsion cutoff".into()));}
        let words = [to_u32(nat,"repulsion atoms")?,images, to_u32(types,"repulsion species")?,0,
            high.to_bits(),low.to_bits(),u32::from(finite),0];
        let params = if finite {
            // The template pass squares the cutoff once for both energy and response.
            // A writable uniform cannot share the immutable uniform cache.
            self.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("finite repulsion dimensions"),
                contents: bytemuck::cast_slice(&words),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE,
            })
        } else {
            self.create_uniform("periodic repulsion dimensions", &words)
        };
        let atoms = self.create_storage("periodic repulsion species",&atoms)?;
        let pairs = self.create_storage("periodic repulsion element pairs",&pairs)?;
        let matrix = self.create_output::<f32>("periodic repulsion matrix",square)?;
        let step = super::gxtb_resident_response::Step::new(self,"gxtb_periodic_repulsion_main",
            &[(0,&params),(1,geometry),(2,shifts),(3,&atoms),(4,&pairs),(5,&matrix),(6,status)],
            linear_workgroups_2d(to_u32(if finite { square.div_ceil(64) } else { square },"repulsion matrix")?))?;
        Ok((matrix,step,[params,shifts.clone(),atoms,pairs]))
    }

    pub(crate) fn resident_tb_plan(&self,structure:&mctc::io::Structure,basis:&crate::basis::BasisSet,
        hardness:&[f32],reference:&[f32],rcut:f32,screening:f32,translations:ndarray::ArrayView2<'_,f64>,
        one:&GxtbOneElectronResident)->Result<PotentialPlanes> {
        let geometry=one.periodic_geometry.as_ref().ok_or_else(||Error::InvalidInput("periodic TB needs geometry".into()))?;
        self.periodic_tb_plan(structure,basis,hardness,reference,rcut,screening,translations,geometry.coulomb_images()?,Some(&geometry.descriptor_images))
    }
    // Preserve both table words until the device forms the small TB1 reference charge.
    pub(crate) fn finite_shell_laws(k: usize, l: usize) -> [[u32; 4]; 3] {
        use crate::xtb::gxtb_xtb_param_data as table;
        let occ = packed_words(table::H0_REFERENCE_OCC[k][l]);
        let zeff = packed_words(table::TB1_ZEFFSH[k][l]);
        [
            [table::TB1_SHELL_IPEA[k][l], table::TB1_IPEA_CN[k],
             table::HUBBARD_PARAMETER[k], table::TB2_HUBBARD_CN[k]]
                .map(|v| (v as f32).to_bits()),
            [table::TB2_SHELL_HUBBARD[k][l] as f32, occ[0], zeff[0],
             table::TB3_HUBBARD_DERIVS[k] as f32].map(f32::to_bits),
            [table::TB3_KSHELL_GLOBAL[l] as f32, table::TB4_KSHELL_GLOBAL[l] as f32,
             occ[1], zeff[1]].map(f32::to_bits),
        ]
    }

    fn periodic_tb_plan(
        &self,
        structure: &mctc::io::Structure,
        basis: &crate::basis::BasisSet,
        shell_hardness: &[f32],
        reference_shell_charge: &[f32],
        rcut: f32,
        screening: f32,
        tb3_translations: ndarray::ArrayView2<'_, f64>,
        ws:&CoulombImages,
        moving:Option<&DescriptorImages>,
    ) -> Result<PotentialPlanes> {
        let nsh = basis.nsh;
        let nat = structure.natoms;
        let shell_square = nsh.checked_mul(nsh).ok_or_else(|| {
            Error::InvalidInput("periodic TB shell extent overflows usize".into())
        })?;
        if structure.periodic != mctc::io::PeriodicBoundary::Bulk
            || nsh == 0
            || nat == 0
            || basis.sh2at.len() != nsh
            || shell_hardness.len() != nsh
            || reference_shell_charge.len() != nsh
            || shell_hardness
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || reference_shell_charge
                .iter()
                .any(|value| !value.is_finite())
            || !rcut.is_finite()
            || rcut <= 1.0
            || !screening.is_finite()
            || screening < 0.0
            || tb3_translations.ncols() != 3
            || tb3_translations.iter().any(|value| !value.is_finite())
        {
            return Err(Error::InvalidInput(
                "periodic TB compact static inputs are inconsistent".into(),
            ));
        }
        for (shell, &atom) in basis.sh2at.iter().enumerate() {
            if atom >= nat {
                return Err(Error::InvalidInput(format!(
                    "periodic TB shell {shell} maps outside {nat} atoms"
                )));
            }
        }

        let geometry = crate::coulomb::shell::periodic_shell_coulomb_geometry_f32(structure)?;
        let pair_count = nat.checked_mul(nat).ok_or_else(|| {
            Error::InvalidInput("periodic TB atom-pair extent overflows usize".into())
        })?;
        if geometry.positions.len() != nat
            || geometry.pair_offsets.len() != pair_count + 1
            || !geometry.alpha.is_finite()
            || geometry.alpha <= 0.0
            || !geometry.volume.is_finite()
            || geometry.volume <= 0.0
        {
            return Err(Error::InvalidInput(
                "periodic TB compact geometry has inconsistent extent or Ewald parameters".into(),
            ));
        }

        let mut fdata = Vec::<[f32; 4]>::new();
        let positions_offset = fdata.len();
        fdata.extend_from_slice(&geometry.positions);
        let append_scalars = |target: &mut Vec<[f32; 4]>, values: &[f32]| -> usize {
            let offset = target.len();
            for chunk in values.chunks(4) {
                let mut packed = [0.0_f32; 4];
                packed[..chunk.len()].copy_from_slice(chunk);
                target.push(packed);
            }
            offset
        };
        let hardness_offset = append_scalars(&mut fdata, shell_hardness);
        let reference_offset = append_scalars(&mut fdata, reference_shell_charge);
        let direct_offset = fdata.len();
        let direct_count = geometry.direct_translations.len();
        fdata.extend_from_slice(&geometry.direct_translations);
        let reciprocal_offset = fdata.len();
        let reciprocal_count = geometry.reciprocal_translations.len();
        fdata.extend_from_slice(&geometry.reciprocal_translations);
        let ws_offset = fdata.len();
        fdata.extend_from_slice(&geometry.ws_translations);
        let tb3_translations_offset = fdata.len();
        if let Some(images) = moving {
            fdata.resize(tb3_translations_offset + images.count, [0.0;4]);
        } else if tb3_translations.nrows() == 0 {
            fdata.push([0.0; 4]);
        } else {
            for row in tb3_translations.rows() {
                let packed = [row[0] as f32, row[1] as f32, row[2] as f32, 0.0];
                if packed[..3].iter().any(|value| !value.is_finite()) {
                    return Err(Error::InvalidInput(
                        "periodic TB3 translation exceeds finite f32 range".into(),
                    ));
                }
                fdata.push(packed);
            }
        }
        let tb3_translation_count = fdata.len() - tb3_translations_offset;

        let mut idata = Vec::with_capacity(nsh);
        for &atom in &basis.sh2at {
            idata.push(to_u32(atom, "periodic TB shell atom")?);
        }

        let storage_alignment = self.device.limits().min_storage_buffer_offset_alignment as usize;
        let float_alignment = storage_alignment.div_ceil(size_of::<f32>()).max(1);
        let offsite_offset = 0usize;
        let second_offset = nsh
            .checked_add(float_alignment - 1)
            .and_then(|value| value.checked_div(float_alignment))
            .and_then(|value| value.checked_mul(float_alignment))
            .ok_or_else(|| {
                Error::InvalidInput("periodic TB static alignment overflows usize".into())
            })?;
        let tau_offset = second_offset
            .checked_add(shell_square)
            .and_then(|value| value.checked_add(float_alignment - 1))
            .and_then(|value| value.checked_div(float_alignment))
            .and_then(|value| value.checked_mul(float_alignment))
            .ok_or_else(|| {
                Error::InvalidInput("periodic TB3 static alignment overflows usize".into())
            })?;
        let output_count = tau_offset.checked_add(shell_square).ok_or_else(|| {
            Error::InvalidInput("periodic TB static output extent overflows usize".into())
        })?;

        let params = [
            [
                to_u32(nsh, "periodic TB shell count")?,
                to_u32(nat, "periodic TB atom count")?,
                to_u32(offsite_offset, "periodic TB offsite offset")?,
                to_u32(second_offset, "periodic TB second-order offset")?,
            ],
            [
                to_u32(positions_offset, "periodic TB positions offset")?,
                to_u32(hardness_offset, "periodic TB hardness offset")?,
                to_u32(reference_offset, "periodic TB reference-charge offset")?,
                to_u32(direct_offset, "periodic TB direct offset")?,
            ],
            [
                to_u32(direct_count, "periodic TB direct count")?,
                to_u32(reciprocal_offset, "periodic TB reciprocal offset")?,
                to_u32(reciprocal_count, "periodic TB reciprocal count")?,
                to_u32(ws_offset, "periodic TB Wigner-Seitz offset")?,
            ],
            [
                0,0,0,to_u32(ws.count+1,"Coulomb row stride")?,
            ],
            [
                geometry.alpha.to_bits(),
                geometry.volume.to_bits(),
                rcut.to_bits(),
                screening.to_bits(),
            ],
            [
                to_u32(tb3_translations_offset, "periodic TB3 translations offset")?,
                to_u32(tb3_translation_count, "periodic TB3 translation count")?,
                to_u32(tau_offset, "periodic TB3 tau offset")?,
                0,
            ],
        ];
        let params = self.create_uniform("periodic TB static producer parameters", &params);
        let fdata = self.create_storage("periodic TB compact geometry values", &fdata)?;
        let idata = self.create_storage("periodic TB compact topology", &idata)?;
        let output = self.create_output::<f32>("periodic TB static operators", output_count)?;
        let mut steps=Vec::new();
        if let Some(images) = moving { steps.push(images.pack(self,&fdata,tb3_translations_offset,false)?); }
        steps.extend([
            Step::new(self,"gxtb_periodic_tb2_static_main",&[(0,&params),(1,&fdata),(2,&idata),(3,&output),(4,&ws.membership)],
                [to_u32(shell_square.div_ceil(64),"periodic TB2 groups")?,1,1])?,
            Step::new(self,"gxtb_periodic_tb1_static_main",&[(0,&params),(1,&fdata),(2,&idata),(3,&output)],
                [to_u32(nsh.div_ceil(64),"periodic TB1 groups")?,1,1])?,
        ]);
        Ok(PotentialPlanes {output,values:fdata,scalar:hardness_offset*4,steps,
            offsets:[offsite_offset,second_offset,tau_offset].map(|offset|offset as u64*4)})
    }
    fn periodic_aes_plan(
        &self,
        structure: &mctc::io::Structure,
        reference_distances: &[f32],
        dipole_response: &[f32],
        damping: super::super::GxtbAesDampingF32,
        weights: super::super::GxtbAesWeightsF32,
        ws:&CoulombImages,
    ) -> Result<PotentialPlanes> {
        let nat = structure.natoms;
        let pair_count = nat.checked_mul(nat).ok_or_else(|| {
            Error::InvalidInput("periodic AES pair extent overflows usize".into())
        })?;
        let output_count = pair_count.checked_mul(72).ok_or_else(|| {
            Error::InvalidInput("periodic AES operator extent overflows usize".into())
        })?;
        if structure.periodic != mctc::io::PeriodicBoundary::Bulk
            || nat == 0
            || reference_distances.len() != pair_count
            || dipole_response.len() != nat
            || reference_distances.iter().any(|value| !value.is_finite())
            || dipole_response.iter().any(|value| !value.is_finite())
            || damping
                .amplitudes
                .into_iter()
                .chain(damping.slopes)
                .chain([
                    weights.charge_dipole,
                    weights.dipole_dipole,
                    weights.charge_quadrupole,
                    weights.dipole_quadrupole,
                    weights.quadrupole_quadrupole,
                ])
                .any(|value| !value.is_finite())
        {
            return Err(Error::InvalidInput(
                "periodic AES compact static inputs are inconsistent".into(),
            ));
        }

        let geometry = crate::coulomb::multipole::periodic_multipole_geometry_f32(structure)?;
        if !geometry.alpha.is_finite()
            || geometry.alpha <= 0.0
            || !geometry.volume.is_finite()
            || geometry.volume <= 0.0
            || geometry.pair_offsets.len() != pair_count + 1
            || geometry.positions.len() != nat
        {
            return Err(Error::InvalidInput(
                "periodic AES compact geometry has inconsistent extent or Ewald parameters".into(),
            ));
        }

        let mut fdata = Vec::<[f32; 4]>::new();
        let positions_offset = fdata.len();
        fdata.extend_from_slice(&geometry.positions);
        let mut append_scalars = |values: &[f32]| -> usize {
            let offset = fdata.len();
            for chunk in values.chunks(4) {
                let mut packed = [0.0_f32; 4];
                packed[..chunk.len()].copy_from_slice(chunk);
                fdata.push(packed);
            }
            offset
        };
        let reference_offset = append_scalars(reference_distances);
        let response_offset = append_scalars(dipole_response);
        let direct_offset = fdata.len();
        let direct_count = geometry.direct_translations.len();
        fdata.extend_from_slice(&geometry.direct_translations);
        let reciprocal_offset = fdata.len();
        let reciprocal_count = geometry.reciprocal_translations.len();
        fdata.extend_from_slice(&geometry.reciprocal_translations);
        let ws_offset = fdata.len();
        fdata.extend_from_slice(&geometry.ws_translations);
        // Same independently bounded support as the physical CPU DQ/QQ owner.
        let higher_owner=crate::xtb::gxtb::multipole::electrostatics::Electrostatics::from_gxtb_tables(structure)?;
        let higher_images=higher_owner.moving_higher_rank_images(structure)?;
        let higher_offset=fdata.len();
        fdata.extend(higher_images.iter().map(|r|[r[0] as f32,r[1] as f32,r[2] as f32,0.0]));


        let params = [
            [
                to_u32(nat, "periodic AES atom count")?,
                to_u32(positions_offset, "periodic AES positions offset")?,
                to_u32(reference_offset, "periodic AES reference offset")?,
                to_u32(response_offset, "periodic AES response offset")?,
            ],
            [
                to_u32(direct_offset, "periodic AES direct offset")?,
                to_u32(direct_count, "periodic AES direct count")?,
                to_u32(reciprocal_offset, "periodic AES reciprocal offset")?,
                to_u32(reciprocal_count, "periodic AES reciprocal count")?,
            ],
            [
                to_u32(ws_offset, "periodic AES Wigner-Seitz offset")?,
                0,
                to_u32(ws.count+1,"Coulomb row stride")?,
                0,
            ],
            [
                geometry.alpha.to_bits(),
                geometry.volume.to_bits(),
                damping.amplitudes[0].to_bits(),
                damping.amplitudes[1].to_bits(),
            ],
            [
                damping.slopes[0].to_bits(),
                damping.slopes[1].to_bits(),
                weights.charge_dipole.to_bits(),
                weights.dipole_dipole.to_bits(),
            ],
            [weights.charge_quadrupole.to_bits(), 0, 0, 0],
            [to_u32(higher_offset,"AES higher image offset")?,to_u32(higher_images.len(),"AES higher image count")?,damping.amplitudes[2].to_bits(),damping.amplitudes[3].to_bits()],
            [damping.slopes[2].to_bits(),damping.slopes[3].to_bits(),weights.dipole_quadrupole.to_bits(),weights.quadrupole_quadrupole.to_bits()],
        ];
        let params = self.create_uniform("periodic AES static producer parameters", &params);
        let fdata = self.create_storage("periodic AES compact geometry values", &fdata)?;
        let output = self.create_output::<f32>("periodic Ewald AES operator", output_count)?;
        let steps=vec![Step::new(self,"gxtb_periodic_aes_static_main",&[(0,&params),(1,&fdata),(2,&ws.membership),(3,&output)],
            [to_u32(pair_count.div_ceil(64),"periodic AES groups")?,1,1])?];
        Ok(PotentialPlanes {output,values:fdata,scalar:response_offset*4,steps,offsets:[0;3]})
    }

    pub(crate) fn install_periodic_potential(
        &self,
        structure: &mctc::io::Structure,
        reference_distances: &[f32],
        dipole_response: &[f32],
        damping: super::super::GxtbAesDampingF32,
        weights: super::super::GxtbAesWeightsF32,
        basis:&crate::basis::BasisSet,
        one:&GxtbOneElectronResident,
        tb:PotentialPlanes,
    ) -> Result<()> {
        let geometry=one.periodic_geometry.as_ref().ok_or_else(||Error::InvalidInput("periodic AES needs geometry".into()))?;
        let aes=self.periodic_aes_plan(structure,reference_distances,dipole_response,damping,weights,geometry.coulomb_images()?)?;
        let mut laws=Vec::new();
        use crate::xtb::{gxtb::charge,gxtb_xtb_param_data as table};
        for atom in &structure.elements {laws.push([table::AES_DIPOLE_SCALE[atom.atomic_number() as usize-1] as f32,0.0,0.0,0.0]);}
        for (shell,&atom) in basis.sh2at.iter().enumerate() {
            let z=structure.elements[atom].atomic_number() as usize;
            let local=shell-basis.ish_at[atom];
            let error=||Error::InvalidInput("missing TB shell parameters".into());
            laws.push([charge::gxtb_tb1_onsite_chemical_potential(z,local,0.0).ok_or_else(error)? as f32,table::TB1_IPEA_CN[z-1] as f32,
                charge::gxtb_tb2_base_shell_hardness(z,local).ok_or_else(error)? as f32,table::TB2_HUBBARD_CN[z-1] as f32]);
        }
        for &atom in &basis.sh2at {laws.push([f32::from_bits(to_u32(atom,"TB shell owner")?),0.0,0.0,0.0]);}
        let laws=self.create_storage("Coulomb CN response laws",&laws)?;
        let shape=self.create_uniform("Coulomb CN field extents",&[to_u32(structure.natoms,"Coulomb atoms")?,to_u32(basis.nsh,"Coulomb shells")?,
            to_u32(aes.scalar,"AES scale offset")?,to_u32(tb.scalar,"TB hardness offset")?]);
        let mut retained = self
            .gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let potential = retained.as_mut().ok_or_else(|| {
            Error::InvalidInput("periodic AES requires a prepared potential owner".into())
        })?;
        if potential.atom_count != structure.natoms {
            return Err(Error::InvalidInput(
                "periodic AES atom count disagrees with potential".into(),
            ));
        }
        let target=&potential.fused_shell_static;
        let offset=u64::from(potential.fused_shell_offsets0[1])*4;
        if potential.fused_shell_offsets0[0]!=0 || offset+tb.output.size()!=target.size() {
            return Err(Error::InvalidInput("incompatible periodic shell storage layout".into()));
        }
        let inputs=Step::new(self,"gxtb_periodic_potential_inputs_main",&[(0,&shape),(1,&geometry.data),(4,&geometry.descriptors.status),
            (8,&laws),(9,&tb.values),(10,&aes.values),(11,target)],linear_workgroups_2d(to_u32(structure.natoms.max(basis.nsh).div_ceil(64),"potential groups")?))?;
        let mut steps=vec![inputs];steps.extend(tb.steps);steps.extend(aes.steps);
        potential.periodic_plan=Some(PeriodicPotential{steps,source:tb.output,target:target.clone(),offset});
        potential.periodic_aes=Some(aes.output);
        Ok(())
    }

}
