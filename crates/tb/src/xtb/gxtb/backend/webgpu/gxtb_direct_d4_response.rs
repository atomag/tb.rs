use super::*;
use super::super::super::gxtb_resident_d4::{D4Storage, FiniteD4Geometry, FiniteD4Response};
use super::super::super::gxtb_mulliken::AtomMullikenStateGpu;
use crate::disp::d4::ResidentD4;
use dispersion::d4::D4Dispersion as Engine;
use crate::periodic_pair::lattice_images_for_structure_cutoff;
use dispersion::d4::model::rev::ResidentReferences;
use mctc::io::PeriodicBoundary;

// Keep all 53 bits until the GPU subtracts the two endpoints. Each nonzero
// word must be normal because WebGPU can flush subnormal values to zero.
fn coordinate_words(value: f64) -> Result<[f32; 3]> {
    let bits = value.to_bits();
    let sign = ((bits >> 32) as u32) & 0x8000_0000;
    if bits << 1 == 0 {
        return Ok([f32::from_bits(sign); 3]);
    }
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let significand = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    // A chunk with its last bit at depth d represents chunk * 2^(exponent - d).
    // Normalize each chunk separately so the five-bit tail needs no f32 scaling.
    let word = |chunk: u32, depth: i32| -> Result<f32> {
        if chunk == 0 {
            return Ok(0.0);
        }
        let shift = chunk.leading_zeros() - 8;
        let power = exponent - depth + 23 - shift as i32;
        if !(-126..=127).contains(&power) {
            return Err(Error::InvalidInput(
                "finite D4 coordinate requires a nonfinite or subnormal f32 word".into(),
            ));
        }
        let fraction = (chunk << shift) & 0x007f_ffff;
        Ok(f32::from_bits(sign | (((power + 127) as u32) << 23) | fraction))
    };
    Ok([
        word((significand >> 29) as u32, 23)?,
        word(((significand >> 5) & 0x00ff_ffff) as u32, 47)?,
        word((significand & 31) as u32, 52)?,
    ])
}

struct D4Factors {
    neutral: wgpu::Buffer,
    matrix: wgpu::Buffer,
    atm: wgpu::Buffer,
    params: wgpu::Buffer,
    tasks: wgpu::Buffer,
    factors: wgpu::Buffer,
}

fn extent_sum(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|&n| u32::try_from(n).is_ok())
        .ok_or_else(|| Error::InvalidInput("D4 shader extent overflow".into()))
}

fn factor_extents(storage: &D4Storage, n: usize, finite: bool) -> Result<(usize, usize)> {
    let square = product(n, n)?;
    storage.bytes::<[f32; 4]>("C6 factors", square)?;
    storage.bytes::<[[f32; 32]; 2]>("ATM records", n)?;
    if !finite {
        return Ok((square, square));
    }
    // Both triangular shaders invert the ordinal with sqrt(8 * ordinal + 1).
    let pairs = product(n, extent_sum(n, 1)?)? / 2;
    extent_sum(product(8, pairs - 1)?, 1)?;
    Ok((square, pairs))
}

impl WebGpuContext {
    pub(crate) fn resident_d4_references(&self, structure: &Structure) -> Result<ResidentD4> {
        let storage = D4Storage::new(self);
        factor_extents(&storage, structure.natoms, structure.periodic == PeriodicBoundary::None)?;
        let packed = ResidentReferences::new(structure)
            .map_err(|message| Error::InvalidInput(message.into()))?;
        storage.bytes::<u32>("species indices", packed.owners.len())?;
        storage.bytes::<[u32; 8]>("species parameters", packed.species.len())?;
        storage.bytes::<f32>("coordination radii", packed.radii.len())?;
        storage.bytes::<f32>("reference tables", packed.table.len())?;
        // These read-only buffers belong to the topology, outside the geometry pool.
        let references = ResidentD4 {
            owners: self.create_storage("D4 species indices", &packed.owners)?,
            species: self.create_storage("D4 species parameters", &packed.species)?,
            radii: self.create_storage("D4 coordination radii", &packed.radii)?,
            table: self.create_storage("D4 reference tables", &packed.table)?,
            cutoff: Engine::gxtb_current_cutoff(),
            widths: [0.0; 2],
            host: std::sync::OnceLock::new(),
            reference_count: packed.reference_count,
            max_reference_count: packed.max_reference_count,
            atom_species: packed.owners,
            charge: packed.charge,
            moments: packed.moments,
        };
        Ok(references)
    }

    pub(crate) fn finite_scf_dispersion(
        &self,
        structure: &Structure,
        packed: &ResidentD4,
        derivatives: bool,
    ) -> Result<ScfDispersion> {
        let nat = structure.natoms;
        if structure.periodic != PeriodicBoundary::None
            || nat == 0
            || packed.atom_species.len() != nat
            || structure.elements.len() != nat
            || structure.positions.len() != nat
        {
            return Err(Error::InvalidInput("invalid finite D4 atom layout".into()));
        }
        let cutoff = packed.cutoff;
        let [cn, _, _] = coordinate_words(cutoff.cn)?;
        if [cn, cutoff.disp2 as f32, cutoff.disp3 as f32]
            .into_iter()
            .any(|r| r <= 0.0 || !(r * r).is_finite() || r * r == 0.0)
        {
            return Err(Error::InvalidInput("invalid finite D4 cutoff".into()));
        }
        let storage = D4Storage::new(self);
        let positions = extent_sum(1, product(3, nat)?)?;
        storage.bytes::<[f32; 4]>("positions", positions)?;
        storage.bytes::<StaticAtom>("static atoms", nat)?;
        let mut atoms = Vec::with_capacity(nat);
        let mut charge_parameters = Vec::with_capacity(nat);
        // The finite layout uses the unused per-atom prefix for the third word.
        let mut geometry = vec![[0.0_f32; 4]; positions];
        for (i, &kind) in packed.atom_species.iter().enumerate() {
            let kind = kind as usize;
            let p = &structure.positions[i];
            let slot = 1 + nat + 2 * i;
            for axis in 0..3 {
                let [hi, mid, tail] = coordinate_words(p[axis])?;
                geometry[slot][axis] = hi;
                geometry[slot + 1][axis] = mid;
                geometry[1 + i][axis] = tail;
            }
            let r4r2 = packed.moments[kind];
            charge_parameters.push(packed.charge[kind]);
            atoms.push(StaticAtom {
                rep1: [0.0, 0.0, r4r2, 0.0],
                d4_charge: packed.charge[kind],
                ..StaticAtom::zeroed()
            });
        }
        let mut build = Recorder::new(self)?;
        let geometry = build.storage("finite D4 positions", &geometry)?;
        let radii = packed.radii.clone();
        let atoms = build.storage("finite D4 atom parameters", &atoms)?;
        // CN retains the leading 24 bits in its uniform. Both CN passes
        // recover the other 29 bits from the finite image's unused w lane.
        let cn_bits = (cutoff.cn.to_bits() & ((1_u64 << 29) - 1)) as i32;
        let images = build.storage("finite D4 zero image", &[[0, 0, 0, cn_bits]])?;
        let cell = [[0.0; 4]; 3];
        cn_response::pack_geometry(&mut build, cell, &geometry, cn, &atoms, &radii, &images)?;
        let D4Factors { neutral, matrix, atm, params, tasks, factors } = D4Factors::record(
            &mut build, packed, &atoms, cell, &images, derivatives,
        )?;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("finite D4 geometry"),
        });
        encoder.clear_buffer(&build.status, 0, None);
        for step in &build.steps {
            step.encode(self, &mut encoder);
        }
        // Queue order makes the outputs visible to SCF. Only the results survive preparation.
        self.submit(encoder.finish());
        Ok(ScfDispersion::Finite {
            matrix,
            atm,
            charge_parameters,
            status: build.status,
            derivatives: derivatives.then_some(FiniteD4Geometry {
                atoms: neutral, radii, images, cn_cutoff: cn, params, tasks, factors,
            }),
        })
    }
}

pub(crate) struct PeriodicD4 {
    pub(crate) matrix:wgpu::Buffer,
    pub(crate) atm:wgpu::Buffer,
    pub(crate) charge_parameters:Vec<[f32;4]>,
    pub(super) static_atoms:wgpu::Buffer,
    pub(super) domain:cn_response::Domain,
    pub(super) cn_cutoff:f32,
    params:wgpu::Buffer,
    tasks:wgpu::Buffer,
    images:wgpu::Buffer,
    factors:wgpu::Buffer,
    steps:Vec<Step>,
}
impl PeriodicD4 {
    pub(crate) fn new(context:&WebGpuContext, model:&Model,prepared:&PreparedSystem,structure:&Structure,
        packed:&ResidentD4)->Result<Self> {
        let geometry=prepared.device_one_electron.as_ref().and_then(|owner|owner.periodic_geometry.as_ref())
            .ok_or_else(||Error::InvalidInput("periodic dispersion requires a resident geometry".into()))?;
        let nat=structure.natoms;
        if nat==0||nat>1024||packed.atom_species.len()!=nat||model.atomic_numbers().len()!=nat {
            return Err(Error::InvalidInput("invalid periodic D4 atom layout".into()));
        }
        let lattice=&structure.lattice.as_ref().ok_or_else(||Error::InvalidInput("missing D4 cell".into()))?.vectors;
        let cell=std::array::from_fn(|a|[lattice[(0,a)] as f32,lattice[(1,a)] as f32,lattice[(2,a)] as f32,0.0]);
        let rep=&model.repulsion().element;
        let mut atoms=Vec::with_capacity(nat);
        let mut charge_parameters=Vec::with_capacity(nat);
        for (atom,&kind) in packed.atom_species.iter().enumerate() {
            let kind = kind as usize;
            let z=model.atomic_numbers()[atom]-1;
            let charge=packed.charge[kind];
            charge_parameters.push(charge);
            atoms.push(StaticAtom {position_internal:[0.0;4],rep0:[rep.rep_alpha[z] as f32,rep.rep_cn[z] as f32,
                rep.rep_zeff[z] as f32,rep.rep_q[z] as f32], rep1:[0.0,0.0,packed.moments[kind],
                crate::xtb::gxtb_xtb_param_data::AES_DIPOLE_SCALE[z] as f32],d4_charge:charge});
        }
        let mut build=Recorder::new(context)?;
        build.status=geometry.descriptors.status.clone();
        let static_atoms=build.storage("periodic static atom parameters",&atoms)?;
        let cutoff=packed.cutoff;
        let cn_cutoff=cutoff.cn as f32;
        let domain=cn_response::Domain::rev_d4(&mut build,structure,cutoff.cn,&packed.radii)?;
        domain.pack_geometry(&mut build,cell,&geometry.data,cn_cutoff,&static_atoms)?;
        let radius=cutoff.disp2.max(cutoff.disp3);
        let stencil=lattice_images_for_structure_cutoff(structure,radius)?.into_iter().map(|v|[v[0],v[1],v[2],0]).collect::<Vec<_>>();
        let images=build.storage("D4 fixed cell stencil",&stencil)?;
        let D4Factors { matrix, atm, params, tasks, factors, .. } = D4Factors::record(
            &mut build, packed, &static_atoms, cell, &images, false,
        )?;
        Ok(Self{matrix,atm,charge_parameters,static_atoms,domain,cn_cutoff,params,tasks,images,factors,steps:build.steps})
    }
}

impl D4Factors {
    fn record(
        build: &mut Recorder<'_>,
        packed: &ResidentD4,
        static_atoms: &wgpu::Buffer,
        mut cell: [[f32; 4]; 3],
        images: &wgpu::Buffer,
        cache_pair_derivatives: bool,
    ) -> Result<Self> {
        let nat = packed.atom_species.len();
        let cutoff = packed.cutoff;
        let status = build.status.clone();
        let storage = D4Storage::new(build.context);
        let count = usize::try_from(images.size() / size_of::<[i32; 4]>() as u64)
            .map_err(|_| Error::InvalidInput("D4 image count overflow".into()))?;
        product(nat, count)?;
        let split = u32::from(cell == [[0.0; 4]; 3]);
        let (square, pairs) = factor_extents(&storage, nat, split != 0)?;
        let words = product(square, count.div_ceil(32))?;
        let ns = packed.charge.len();
        let nr = packed.reference_count;
        let rows = product(nat, ns)?;
        let weight_count = product(rows, packed.max_reference_count as usize)?;
        let wf = product(nr, 4)?;
        let c6 = extent_sum(wf, product(ns, ns)?)?;
        // The matrix pass overwrites every neighbor word after C6 consumes the weights.
        // Round the scratch allocation to whole float2 entries for the weight binding.
        let scratch_len = weight_count.max(words.div_ceil(2));
        storage.bytes::<[f32; 2]>("weights and ATM neighbors", scratch_len)?;
        let neutral=build.output::<GeometryAtom>("neutral D4 geometry atoms",nat)?;
        let np = build.uniform("neutral D4 atom extent", &[[u32n(nat)?, 0, split, 0], [0; 4]]);
        build.invocations("gxtb_d4_geometry_neutral_main",&[(0,&np),(2,static_atoms),(5,&neutral)],nat)?;
        // Mode zero leaves charge numerators to SCF and ATM. The reference table
        // copies each coefficient to its transpose, so the finite
        // contraction can mirror C6 and exchange the two CN derivatives.
        let flags = if split != 0 { 0x400 } else { 0 };
        let layout = [
            [u32n(nat)?, u32n(ns)?, packed.max_reference_count, u32n(nr)?],
            [0, u32n(wf)?, u32n(c6)?, flags],
        ];
        let rp = build.uniform("D4 reference extents", &layout);
        let scratch = build.output::<[f32; 2]>("D4 weights and ATM neighbors", scratch_len)?;
        let factors = build.output::<[f32; 4]>("D4 geometric C6 and derivatives", square)?;
        let bindings = [
            (0, &rp), (1, &neutral), (2, &packed.owners), (3, &packed.species),
            (4, &packed.table), (5, &scratch), (6, &factors), (7, &status),
        ];
        build.invocations("gxtb_response_d4_weights_main", &bindings, rows)?;
        build.invocations("gxtb_response_d4_c6_main", &bindings, pairs)?;
        let ([pair,mut three],width,screen)=Engine::gxtb_kernel_parameters(packed.widths);
        if !pair.iter().chain(&three).all(|v| v.is_finite()) {
            return Err(Error::InvalidInput("D4 damping exceeds finite f32 range".into()));
        }
        if three[2].abs() < f64::EPSILON as f32 {
            three[2] = 0.0;
        }
        let matrix=build.output::<f32>("D4 geometry pair matrix",square)?;
        let atm=build.output::<[f32;32]>("D4 neutral ATM records",product(2, nat)?)?;
        let mut tasks = [GeometryTask::zeroed(); 2];
        for (i, r) in [cutoff.disp2, cutoff.disp3].into_iter().enumerate() {
            let radius = r as f32;
            let switch = width[i].min(radius);
            let mut p = [pair, three, [screen, switch, 0.0, 0.0], [radius, 0.0, 1.0, 0.0]];
            if split != 0 {
                // p3.x remains the rounded radius for the ordinary comparison.
                let [hi, mid, tail] = coordinate_words(r)?;
                p[2][2] = hi;
                p[2][3] = mid;
                p[3][1] = tail;
                let width_bits = packed.widths[i].to_bits();
                if width_bits << 1 != 0 {
                    // Nonnegative IEEE encodings sort by magnitude. Store the
                    // clipped width as 24 + 29 bits. The tag keeps p3.w normal.
                    let bits = width_bits.min(r.to_bits());
                    let power = (bits >> 52) as i32 - 1023;
                    if width_bits >> 52 >= 0x7ff || !(-126..=127).contains(&power) {
                        return Err(Error::InvalidInput("invalid finite D4 switch width".into()));
                    }
                    let fraction = ((bits >> 29) as u32) & 0x007f_ffff;
                    p[2][1] = f32::from_bits((((power + 127) as u32) << 23) | fraction);
                    p[3][3] = f32::from_bits(0x4000_0000 | (bits as u32 & 0x1fff_ffff));
                }
            }
            tasks[i] = GeometryTask {
                atoms: [0, 0, 0, i as u32 + 2], image_j: [0; 4], image_k: [0; 4], p,
            };
        }
        let tasks=build.storage("D4 pair and triple damping",&tasks)?;
        // cell1.w selects periodic (0), finite energy (1) or finite derivatives (2).
        // Keep cell2.w zero for rounding.
        cell[0][3] = 1.0;
        cell[1][3] = if split != 0 && cache_pair_derivatives { 2.0 } else { split as f32 };
        let matrix_groups = if split != 0 { pairs.div_ceil(64) } else { square };
        let params=build.uniform("D4 fixed cell and atom extent",&GeometryParams{counts:[u32n(nat)?,u32n(nat)?,0,0],cell});
        build.workgroups("gxtb_d4_lattice_matrix_main",&[(0,&params),(1,&neutral),(2,&tasks),(4,&status),
            (6,images),(7,&scratch),(8,&matrix),(9,&factors)],matrix_groups)?;
        build.workgroups("gxtb_d4_lattice_atm_main",&[(0,&params),(1,&neutral),(2,&tasks),(3,&atm),
            (4,&status),(5,&factors),(6,images),(7,&scratch)],nat)?;
        Ok(Self { neutral, matrix, atm, params, tasks, factors })
    }
}

impl PeriodicD4 {
    pub(crate) fn encode(&self,context:&WebGpuContext,encoder:&mut wgpu::CommandEncoder) {
        for step in &self.steps {step.encode(context,encoder);}
    }
    pub(super) fn append(&self,build:&mut Recorder<'_>,charged:&wgpu::Buffer,rows:Rows,out:&wgpu::Buffer)->Result<()> {
        let nat=rows.nat;
        let pair=build.output::<[f32;32]>("D4 charged periodic pair response",2*nat)?;
        let status=build.status.clone();
        build.workgroups("gxtb_d4_lattice_pair_main",&[(0,&self.params),(1,charged),(2,&self.tasks),(3,&pair),
            (4,&status),(5,&self.factors),(6,&self.images)],nat)?;
        let routes = response_routes(nat, rows.len, rows.pre_gradient, rows.post_sigma, rows.d4_cn)?;
        for records in [&pair,&self.atm] {build.gather(&routes,64*nat,records,out,true)?;}
        Ok(())
    }
}

fn response_routes(
    nat: usize, len: usize, gradient: usize, sigma: usize, cn: usize,
) -> Result<Vec<Vec<u32>>> {
    let mut routes = vec![Vec::new(); len];
    for atom in 0..nat {
        // Each owner has high and low records. The shader already divides strain
        // by the number of endpoints and emits one full gradient and CN adjoint.
        for plane in [atom, nat + atom] {
            let base = 32 * plane;
            routes[cn + atom].push(u32n(base + 24)?);
            for axis in 0..3 {
                routes[gradient + 3 * atom + axis].push(u32n(base + axis)?);
                for col in 0..3 {
                    routes[sigma + 3 * axis + col].push(u32n(base + 12 + 4 * axis + col)?);
                }
            }
        }
    }
    Ok(routes)
}

impl ScfDispersion {
    pub(in super::super::super) fn finite_response(
        &self,
        context: &WebGpuContext,
        state: &wgpu::Buffer,
        shells: usize,
    ) -> Result<FiniteD4Response> {
        let Self::Finite { derivatives: Some(d4), atm, charge_parameters, .. } = self else {
            return Err(Error::InvalidInput("missing finite D4 derivative geometry".into()));
        };
        let n = charge_parameters.len();
        let storage = D4Storage::new(context);
        let records = product(2, n)?;
        // The gather shader addresses both planes in scalar words.
        product(32, records)?;
        if state.size() != storage.bytes::<AtomMullikenStateGpu>("response state", n)?
            || !state.usage().contains(wgpu::BufferUsages::STORAGE)
            || d4.atoms.size() != storage.bytes::<GeometryAtom>("response atoms", n)?
            || !d4.atoms.usage().contains(wgpu::BufferUsages::STORAGE)
            || atm.size() != storage.bytes::<[f32; 32]>("ATM records", records)?
            || !atm.usage().contains(wgpu::BufferUsages::STORAGE)
        {
            return Err(Error::InvalidInput("invalid finite D4 response buffers".into()));
        }
        let sigma = product(3, n)?;
        let rows = extent_sum(sigma, 9)?;
        // Only the readback test appends a status word and one exchange word per shell.
        let extra_rows = if shells == 0 { 0 } else { extent_sum(shells, 1)?.div_ceil(2) };
        let output_rows = extent_sum(rows, extra_rows)?;
        storage.bytes::<[f32; 2]>("response output", output_rows)?;
        let mut build = Recorder::new(context)?;
        let status = build.status.clone();
        // Both spin layouts store charge_magnet.x at the start of each record.
        let stride = size_of::<AtomMullikenStateGpu>() / size_of::<f32>();
        let params = build.uniform("finite D4 response layout", &[
            [u32n(n)?, u32n(stride)?, 0, 0], [0; 4],
        ]);
        build.invocations("gxtb_finite_d4_charges_main", &[
            (0, &params), (3, &d4.atoms), (6, state),
        ], n)?;
        let pair = build.output::<[f32; 32]>("finite D4 pair response", records)?;
        build.workgroups("gxtb_d4_lattice_pair_main", &[
            (0, &d4.params), (1, &d4.atoms), (2, &d4.tasks), (3, &pair),
            (4, &status), (5, &d4.factors), (6, &d4.images),
        ], n)?;

        let output = build.output::<[f32; 2]>(
            "finite D4 gradient, strain and handoff", output_rows,
        )?;
        // One thread owns each atom. Nine groups reduce the strain components.
        // The combined CN adjoint replaces the charge after the last pair read.
        build.workgroups("gxtb_finite_d4_gather_main", &[
            (0, &params), (3, &d4.atoms), (4, &status), (7, &pair), (8, atm), (9, &output),
        ], extent_sum(n.div_ceil(64), 9)?)?;
        // CN strain can now overwrite the first plane of the pair records.
        let domain = cn_response::Domain::finite_d4(pair, &d4.radii, &d4.images, n);
        domain.append(&mut build, &d4.atoms, [[0.0; 4]; 3], 2, d4.cn_cutoff, 7.5, 0, sigma, &output)?;
        Ok(FiniteD4Response {
            steps: build.steps,
            status,
            output,
            rows,
            #[cfg(test)]
            values: Vec::new(),
        })
    }
}
