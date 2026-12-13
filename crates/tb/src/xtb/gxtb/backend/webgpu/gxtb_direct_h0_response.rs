//! Bounded direct dual-basis H0/Pulay response; all integral Jets are device-produced.
use super::*;
use crate::basis::BasisSet;
use crate::periodic_pair::lattice_images_for_structure_cutoff;
use crate::xtb::h0::CoreHamiltonian;
use super::super::super::gxtb_periodic::{PeriodicBasis, ANGULAR_SCALE, SHELL_CONSTANTS};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IntegralParams {
    counts: [u32; 4],
    values: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct H0Pair {
    // row shell, column shell, mode flags, f32 multiplicity bits
    meta: [u32; 4],
    // Mode 32 stores displacement bits in the three image slots.
    image_scale: [i32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct H0Shell {
    indices: [u32; 4],
    parameters: [f32; 4],
    polynomial: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DiatomicShell {
    indices: [u32; 4],
    scales: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct H0Params {
    counts: [u32; 4],
    offsets: [u32; 4],
    more: [u32; 4],
    cell: [[f32; 4]; 3],
    magnetic: [u32; 4],
}
const MAX_BATCH: usize = 1024;
const WORKSPACE_BUDGET: usize = 16 * 1024 * 1024;

pub(super) fn batch_capacity(nc: usize, ns: usize, binding_limit: usize) -> Result<usize> {
    let jet = size_of::<[[f32; 4]; 2]>();
    let cart = product(product(19, product(nc, nc)?)?, jet)?;
    let spherical = product(product(19, product(ns, ns)?)?, jet)?;
    let scaled = product(product(ns, ns)?, jet)?;
    let per_pair = cart + spherical + scaled + size_of::<H0Pair>() + size_of::<[f32; 40]>();
    let capacity = MAX_BATCH
        .min(WORKSPACE_BUDGET / per_pair)
        .min(binding_limit / cart);
    if capacity == 0 {
        return Err(Error::InvalidInput(
            "H0 response workspace exceeds device limits".into(),
        ));
    }
    Ok(if capacity >= 64 {
        capacity / 64 * 64
    } else {
        capacity
    })
}
// The H0 gather finishes before the first ACP window writes this storage.
pub(super) struct Scratch {
    pub(super) cartesian: wgpu::Buffer,
    pub(super) spherical: wgpu::Buffer,
    pub(super) window: endpoints::Window,
    pub(super) acp_capacity: usize,
    pub(super) acp_cart: usize,
    pub(super) acp_sph: usize,
}

struct Work<'a> {
    positions: wgpu::Buffer,
    atoms: wgpu::Buffer,
    shells: wgpu::Buffer,
    diatomic: wgpu::Buffer,
    normal: &'a PeriodicBasis,
    h0: &'a PeriodicBasis,
    scratch: &'a Scratch,
    scaled: wgpu::Buffer,
    capacity: usize,
    cartesian_elements: usize,
    spherical_elements: usize,
    basis: &'a BasisSet,
    normal_basis: &'a BasisSet,
    sources: Sources,
    input: &'a wgpu::Buffer,
    rows: Rows,
    output: &'a wgpu::Buffer,
    cell: [[f32; 4]; 3],
}

pub(super) fn append(
    build: &mut Recorder<'_>,
    structure: &Structure,
    prepared: &PreparedSystem,
    geometry: &super::super::gxtb_periodic::PeriodicResponseGeometry,
    accuracy: f64,
    sources: Sources,
    input: &wgpu::Buffer,
    rows: Rows,
    output: &wgpu::Buffer,
    cell: [[f32; 4]; 3],
) -> Result<Scratch> {
    let initial_steps = build.steps.len();
    let basis = &prepared.h0_basis;
    let normal_basis = &prepared.acp_basis;
    if basis.nao() != normal_basis.nao()
        || basis.nsh != normal_basis.nsh
        || basis.sh2at != normal_basis.sh2at
        || basis.ish_at.len() != structure.natoms
        || basis.iao_sh != normal_basis.iao_sh
        || basis.nao_sh != normal_basis.nao_sh
        || !accuracy.is_finite()
        || accuracy <= 0.0
        || accuracy >= 1.0
    {
        return Err(Error::InvalidInput(
            "inconsistent direct H0 dual-basis layout or accuracy".into(),
        ));
    }
    let [normal, h0] = &geometry.bases;
    let finite = structure.periodic == mctc::io::PeriodicBoundary::None;
    if finite != geometry.finite_ranges.is_some() {
        return Err(Error::InvalidInput("H0 response image layout mismatch".into()));
    }
    let h0_model = if finite { None } else { Some(CoreHamiltonian::new_gxtb(structure, basis)?) };
    let combined = &geometry.acp.response_shells;
    let projectors = combined.get(basis.nsh..).filter(|p| !p.is_empty())
        .ok_or_else(|| Error::InvalidInput("missing ACP projectors".into()))?;
    let endpoints = if finite {
        Some(endpoints::Molecular::new(build, basis, projectors)?)
    } else { None };
    let mut shells = Vec::with_capacity(basis.nsh);
    let mut diatomic = Vec::with_capacity(basis.nsh);
    let mut maximum_l = 0;
    for shell in 0..basis.nsh {
        let atom = basis.sh2at[shell];
        let local = shell - basis.ish_at[atom];
        let typ = basis.atom_types[atom];
        if local > 3 || basis.nao_sh[shell] != 2 * local + 1 {
            return Err(Error::InvalidInput(
                "direct H0 requires contiguous s/p/d/f shells".into(),
            ));
        }
        maximum_l = maximum_l.max(local);
        let z = usize::from(structure.elements[atom].atomic_number()) - 1;
        let (parameters, polynomial) = if let Some(model) = &h0_model {
            (
                [model.selfenergy[[local, typ]] as f32, -model.kcn[[local, typ]] as f32,
                    model.rad[typ] as f32, 0.0],
                [model.shpoly[[local, typ]] as f32, model.shpoly2[[local, typ]] as f32,
                    model.shpoly4[[local, typ]] as f32, 0.0],
            )
        } else {
            use crate::xtb::gxtb_xtb_param_data as table;
            let [radius, p0, p1, p2] = SHELL_CONSTANTS[z][local];
            (
                [table::H0_SELFENERGY[z][local] as f32,
                    -(table::H0_CN_SHIFT[z][local] as f32),
                    radius, 0.0],
                [p0, p1, p2, 0.0],
            )
        };
        shells.push(H0Shell {
            indices: [
                u32n(atom)?,
                u32n(basis.iao_sh[shell])?,
                u32n(local)?,
                u32n(shell)?,
            ],
            parameters,
            polynomial,
        });
        let scales = crate::xtb::gxtb_xtb_param_data::H0_DIAT_SCALE
            [usize::from(structure.elements[atom].atomic_number()) - 1];
        let end = endpoints.as_ref().map_or(0, |layout| layout.ends[shell]);
        diatomic.push(DiatomicShell {
            indices: [u32n(atom)?, u32n(local)?, u32n(end)?, 0],
            scales: [scales[0] as f32, scales[1] as f32, scales[2] as f32, 0.0],
        });
    }
    let nc = (maximum_l + 1) * (maximum_l + 2) / 2;
    let ns = 2 * maximum_l + 1;
    let limit = build.context.device.limits().max_storage_buffer_binding_size as usize;
    let mut capacity = batch_capacity(nc, ns, limit)?;
    let lp = projectors.iter().map(|s| s[3] as usize).max().unwrap();
    if lp > 3 {
        return Err(Error::InvalidInput("GPU ACP response supports s/p/d/f shells".into()));
    }
    let pc = (lp + 1) * (lp + 2) / 2;
    let ps = 2 * lp + 1;
    // Keep each stage's window boundaries and reduction order.
    let mut acp_capacity = batch_capacity(nc.max(pc), ns.max(ps), limit)?;
    let finite_extent = endpoints.as_ref().map_or(0, |layout| layout.ends[basis.nsh - 1]);
    if finite {
        capacity = capacity.min(finite_extent);
        acp_capacity = acp_capacity.min(product(basis.nsh, projectors.len())?);
    }
    let acp_cart = nc * pc;
    let acp_sph = ns * ps;
    let scratch = Scratch {
        cartesian: build.output::<[f32; 8]>("shared response cartesian Jets",
            (capacity * 19 * nc * nc).max(acp_capacity * acp_cart))?,
        spherical: build.output::<[f32; 8]>("shared response spherical Jets",
            (capacity * 19 * ns * ns).max(acp_capacity * acp_sph))?,
        window: endpoints::Window {
            records: build.output::<f32>("shared response endpoint records",
                product(capacity.max(basis.nsh), 40)?.max(acp_capacity * 32))?,
            pairs: build.output::<H0Pair>("shared response pair window", capacity.max(acp_capacity))?,
            endpoints,
        },
        acp_capacity, acp_cart, acp_sph,
    };
    let work = Work {
        positions: geometry.acp.positions.clone(),
        atoms: geometry.data.clone(),
        shells: build.storage("H0 response immutable shell tables", &shells)?,
        diatomic: build.storage("H0 response diatomic tables", &diatomic)?,
        normal,
        h0,
        scratch: &scratch,
        scaled: build
            .output::<[[f32; 4]; 2]>("H0 response bounded scaled Jets", capacity * ns * ns)?,
        capacity,
        cartesian_elements: nc * nc,
        spherical_elements: ns * ns,
        basis,
        normal_basis,
        sources,
        input,
        rows,
        output,
        cell,
    };
    if let Some(ranges) = &geometry.finite_ranges {
        let scales = build.storage("finite H0 angular scales", &ANGULAR_SCALE)?;
        for first in (0..finite_extent).step_by(work.capacity) {
            let count = (finite_extent - first).min(work.capacity);
            let extent = build.uniform("finite H0 pair window",
                &[u32n(first)?, u32n(count)?, u32n(basis.nsh)?, u32n(structure.natoms)?]);
            build.invocations("gxtb_finite_h0_window_main", &[
                (9, &extent), (10, &work.diatomic), (11, ranges), (12, &scales), (13, &scratch.window.pairs),
                (14, &work.atoms),
            ], count)?;
            work.flush(build, first, count, false, None)?;
        }
    } else if let Some(h0_model) = &h0_model {
        let lattice = &structure.lattice.as_ref()
            .ok_or_else(|| Error::InvalidInput("missing periodic H0 response cell".into()))?.vectors;
        for anisotropy in [false, true] {
            let cutoff = if anisotropy {
                normal_basis.realspace_cutoff(None)
            } else {
                basis.realspace_cutoff(Some(accuracy))
            };
            let images = lattice_images_for_structure_cutoff(structure, cutoff)?;
            let mut domain = image_directory::Domain::new(lattice, images)?;
            let cutoff2 = cutoff * cutoff;
            for atom in 0..structure.natoms {
                for other in 0..=atom {
                    for li in 0..basis.nsh_at[atom] {
                        let col = basis.ish_at[atom] + li;
                        for lj in 0..basis.nsh_at[other] {
                            let row = basis.ish_at[other] + lj;
                            let radius2 = |minimum: &[f64], intcut: f64| {
                                intcut * (minimum[col].recip() + minimum[row].recip()) * (1.0 + 1e-5)
                            };
                            let mut support = radius2(&normal.minimum, normal_basis.intcut);
                            if !anisotropy {
                                support = support.max(radius2(&h0.minimum, basis.intcut));
                            }
                            domain.push([row, col], [other, atom],
                                crate::adjlist::AdjacencyList::epsilon_at(cutoff2), cutoff2.min(support),
                                if anisotropy { 16 } else { 7 }, if atom == other { 1.0 } else { 2.0 },
                                h0_model.hscale[[lj, li, basis.atom_types[other], basis.atom_types[atom]]] as f32,
                                false)?;
                            if other == atom && (!anisotropy || row <= col) {
                                domain.push([row, col], [atom, atom], 0.0, 0.0,
                                    if anisotropy { 16 } else { 10 }, 0.0, 0.0, true)?;
                            }
                        }
                    }
                }
            }
            let directory = domain.record(build, &work.atoms, structure.natoms)?;
            for first in (0..domain.extent).step_by(work.capacity) {
                let count = (domain.extent - first).min(work.capacity);
                directory.window(build, first, count, &scratch.window.pairs)?;
                work.flush(build, first, count, anisotropy, Some(&domain))?;
            }
        }
    }
    let params = build.uniform("H0 response onsite parameters", &work.params(basis.nsh)?);
    let records = &scratch.window.records;
    let status = build.status.clone();
    build.invocations(
        "gxtb_response_h0_onsite_main",
        &[
            (0, &params),
            (1, &work.atoms),
            (2, &work.shells),
            (4, input),
            (7, records),
            (8, &status),
        ],
        basis.nsh,
    )?;
    let mut routes = vec![Vec::new(); rows.len];
    for shell in 0..basis.nsh {
        routes[rows.post_cn + basis.sh2at[shell]].push(u32n(40 * shell + 24)?);
    }
    build.gather(&routes, product(basis.nsh, 40)?, records, output, true)?;
    #[cfg(test)]
    eprintln!(
        "DIRECT_H0_PLAN shells={} normal_primitives={} h0_primitives={} stages={}",
        basis.nsh,
        work.normal.nprim,
        work.h0.nprim,
        build.steps.len() - initial_steps
    );
    let _ = initial_steps;
    Ok(scratch)
}
impl Work<'_> {
    fn params(&self, count: usize) -> Result<H0Params> {
        Ok(H0Params {
            counts: [
                u32n(count)?,
                u32n(self.basis.nsh)?,
                u32n(self.rows.nat)?,
                u32n(self.sources.nao)?,
            ],
            offsets: [
                u32n(self.sources.density)?,
                u32n(self.sources.weighted_density)?,
                u32n(self.sources.scalar_potential)?,
                u32n(self.sources.dipole_potential)?,
            ],
            more: [
                u32n(self.sources.quadrupole_potential)?,
                0,
                1,
                u32n(self.spherical_elements)?,
            ],
            cell: self.cell,
            magnetic: [
                u32n(self.sources.magnetic_density)?,
                u32n(self.sources.magnetic_scalar_potential)?,
                u32n(self.sources.magnetic_dipole_potential)?,
                u32n(self.sources.magnetic_quadrupole_potential)?,
            ],
        })
    }
    fn integrate(
        &self,
        build: &mut Recorder<'_>,
        basis: &PeriodicBasis,
        intcut: f64,
        count: usize,
        eht: bool,
    ) -> Result<()> {
        let status = build.status.clone();
        let pairs = &self.scratch.window.pairs;
        let jets = &self.scratch.spherical;
        // One invocation computes all channels of one matrix element.
        let width = if eht { 1 } else { 19 };
        {
            let params = build.uniform(
                "H0 response integral parameters",
                &IntegralParams {
                    counts: [
                        u32n(count)?,
                        u32n(self.basis.nsh)?,
                        u32n(self.rows.nat)?,
                        u32n(basis.nprim)?,
                    ],
                    values: [
                        intcut as f32,
                        (self.cartesian_elements * width) as f32,
                        (self.spherical_elements * width) as f32,
                        if eht { 1.0 } else { 2.0 },
                    ],
                    cell: self.cell,
                },
            );
            let bindings = [
                (0, &params),
                (1, &self.positions),
                (2, &basis.response_shells),
                (3, &basis.response),
                (4, pairs),
                (5, &self.scratch.cartesian),
                (6, jets),
                (7, &status),
            ];
            build.invocations(
                "gxtb_response_integral_cartesian_packed_main",
                &bindings,
                product(count, self.cartesian_elements)?,
            )?;
            build.invocations(
                "gxtb_response_integral_spherical_packed_main",
                &bindings,
                product(count, self.spherical_elements)?,
            )?;
        }
        Ok(())
    }
    fn flush(
        &self,
        build: &mut Recorder<'_>,
        first: usize,
        count: usize,
        anisotropy: bool,
        domain: Option<&image_directory::Domain>,
    ) -> Result<()> {
        let status = build.status.clone();
        let pairs = &self.scratch.window.pairs;
        if !anisotropy {
            self.integrate(build, self.h0, self.basis.intcut, count, true)?;
            let params = build.uniform(
                "H0 response diatomic parameters",
                &GeometryParams {
                    counts: [
                        u32n(count)?,
                        u32n(self.basis.nsh)?,
                        u32n(self.rows.nat)?,
                        u32n(self.spherical_elements)?,
                    ],
                    cell: self.cell,
                },
            );
            build.workgroups(
                "gxtb_response_diatomic_main",
                &[
                    (0, &params),
                    (1, &self.positions),
                    (2, &self.diatomic),
                    (3, pairs),
                    (4, &self.scratch.spherical),
                    (5, &self.scaled),
                    (6, &status),
                ],
                count,
            )?;
        }
        self.integrate(build, self.normal, self.normal_basis.intcut, count, false)?;
        let params = build.uniform("H0 response contraction parameters", &self.params(count)?);
        build.workgroups(
            "gxtb_response_h0_contract_main",
            &[
                (0, &params),
                (1, &self.atoms),
                (2, &self.shells),
                (3, pairs),
                (4, self.input),
                (5, &self.scratch.spherical),
                (6, &self.scaled),
                (7, &self.scratch.window.records),
                (8, &status),
            ],
            count,
        )?;
        endpoints::gather(build, &self.scratch.window, self.rows, self.output, first, count, false, domain)
    }
}

