//! Bounded direct dual-basis H0/Pulay response; all integral Jets are device-produced.
use super::*;
use crate::basis::BasisSet;
use crate::periodic_pair::PeriodicPairList;
use crate::xtb::h0::{gxtb_h0_binary_anisotropy_field, CoreHamiltonian};
use crate::xtb::qvszp::gxtb_qvszp_basis_table;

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
    // integer image xyz, f32 hscale bits
    image_scale: [i32; 4],
}
/// One atom/image block with a mask of active s/p/d/f shell products.
/// Enumeration order is identical to the scalar topology traversal.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct H0Group {
    ranges: [u32; 4], // row shell first, column shell first, first ordinal, end
    image: [i32; 4],
    data: [u32; 4], // active mask, row-shell count, mode flags, multiplicity bits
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
}
const MAX_BATCH: usize = 1024;
const WORKSPACE_BUDGET: usize = 16 * 1024 * 1024;

fn batch_capacity(nc: usize, ns: usize, binding_limit: usize) -> Result<usize> {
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
struct BasisBuffers {
    shells: wgpu::Buffer,
    primitives: wgpu::Buffer,
    nprim: usize,
    minimum: Vec<f64>,
}
struct Work<'a> {
    positions: wgpu::Buffer,
    atoms: wgpu::Buffer,
    shells: wgpu::Buffer,
    diatomic: wgpu::Buffer,
    normal: BasisBuffers,
    h0: BasisBuffers,
    cartesian: wgpu::Buffer,
    // H0 Jets die after diatomic scaling; normal Jets reuse the same allocation.
    normal_jets: wgpu::Buffer,
    scaled: wgpu::Buffer,
    records: wgpu::Buffer,
    pairs: wgpu::Buffer,
    hscales: wgpu::Buffer,
    capacity: usize,
    cartesian_stride: usize,
    spherical_stride: usize,
    scaled_stride: usize,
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
    accuracy: f64,
    sources: Sources,
    input: &wgpu::Buffer,
    rows: Rows,
    output: &wgpu::Buffer,
    cell: [[f32; 4]; 3],
    descriptor_atoms: &[wgpu::Buffer; 2],
) -> Result<()> {
    let initial_steps = build.steps.len();
    let basis = &prepared.h0_basis;
    let normal_basis = &prepared.acp_basis;
    if basis.nao() != normal_basis.nao()
        || basis.nsh != normal_basis.nsh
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
    let normal = prepare_basis(build, structure, normal_basis, false, &descriptor_atoms[0])?;
    let h0 = prepare_basis(build, structure, basis, true, &descriptor_atoms[1])?;
    let h0_model = CoreHamiltonian::new_gxtb(structure, basis)?;
    let field = gxtb_h0_binary_anisotropy_field(structure)?;
    let positions = structure
        .positions
        .iter()
        .map(|p| [p.x as f32, p.y as f32, p.z as f32, 0.0])
        .collect::<Vec<_>>();
    let atoms = positions
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            [
                [
                    p[0],
                    p[1],
                    p[2],
                    prepared.state.coordination_numbers().internal()[i] as f32,
                ],
                [
                    field[[i, 0]] as f32,
                    field[[i, 1]] as f32,
                    field[[i, 2]] as f32,
                    0.0,
                ],
            ]
        })
        .collect::<Vec<_>>();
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
        shells.push(H0Shell {
            indices: [
                u32n(atom)?,
                u32n(basis.iao_sh[shell])?,
                u32n(local)?,
                u32n(shell)?,
            ],
            parameters: [
                h0_model.selfenergy[[local, typ]] as f32,
                -h0_model.kcn[[local, typ]] as f32,
                h0_model.rad[typ] as f32,
                0.0,
            ],
            polynomial: [
                h0_model.shpoly[[local, typ]] as f32,
                h0_model.shpoly2[[local, typ]] as f32,
                h0_model.shpoly4[[local, typ]] as f32,
                0.0,
            ],
        });
        let scales = crate::xtb::gxtb_xtb_param_data::H0_DIAT_SCALE
            [usize::from(structure.elements[atom].atomic_number()) - 1];
        diatomic.push(DiatomicShell {
            indices: [u32n(atom)?, u32n(local)?, 0, 0],
            scales: [scales[0] as f32, scales[1] as f32, scales[2] as f32, 0.0],
        });
    }
    let nc = (maximum_l + 1) * (maximum_l + 2) / 2;
    let ns = 2 * maximum_l + 1;
    let capacity = batch_capacity(
        nc,
        ns,
        build
            .context
            .device
            .limits()
            .max_storage_buffer_binding_size as usize,
    )?;
    let mut hscales = Vec::with_capacity(product(basis.nsh, basis.nsh)?);
    for row in 0..basis.nsh {
        let j = basis.sh2at[row];
        let lj = row - basis.ish_at[j];
        for col in 0..basis.nsh {
            let i = basis.sh2at[col];
            let li = col - basis.ish_at[i];
            hscales
                .push(h0_model.hscale[[lj, li, basis.atom_types[j], basis.atom_types[i]]] as f32);
        }
    }
    let work = Work {
        positions: build.storage("H0 response raw positions", &positions)?,
        atoms: build.storage("H0 response atom state", &atoms)?,
        shells: build.storage("H0 response immutable shell tables", &shells)?,
        diatomic: build.storage("H0 response diatomic tables", &diatomic)?,
        normal,
        h0,
        cartesian: build.output::<[[f32; 4]; 2]>(
            "H0 response bounded Cartesian Jets",
            capacity * 19 * nc * nc,
        )?,
        normal_jets: build.output::<[[f32; 4]; 2]>(
            "H0 response shared spherical Jets",
            capacity * 19 * ns * ns,
        )?,
        scaled: build
            .output::<[[f32; 4]; 2]>("H0 response bounded scaled Jets", capacity * ns * ns)?,
        records: build.output::<[f32; 40]>("H0 response bounded endpoint records", capacity)?,
        pairs: build.output::<H0Pair>("H0 response generated pair window", capacity)?,
        hscales: build.storage("H0 response shell scale table", &hscales)?,
        capacity,
        cartesian_stride: 19 * nc * nc,
        spherical_stride: 19 * ns * ns,
        scaled_stride: ns * ns,
        basis,
        normal_basis,
        sources,
        input,
        rows,
        output,
        cell,
    };
    for anisotropy in [false, true] {
        let cutoff = if anisotropy {
            normal_basis.realspace_cutoff(None)
        } else {
            basis.realspace_cutoff(Some(accuracy))
        };
        let pairs = PeriodicPairList::new(structure, cutoff)?;
        let mut groups = Vec::new();
        let mut total = 0usize;
        for pair in pairs.pairs() {
            if pair.is_central_self() {
                continue;
            }
            let r2 = pair
                .displacement(structure)
                .iter()
                .map(|r| r * r)
                .sum::<f64>();
            let nr = basis.nsh_at[pair.jat];
            let mut mask = 0u32;
            for li in 0..basis.nsh_at[pair.iat] {
                for lj in 0..nr {
                    let i = basis.ish_at[pair.iat] + li;
                    let j = basis.ish_at[pair.jat] + lj;
                    let nactive = active(&work.normal.minimum, i, j, r2, normal_basis.intcut);
                    let hactive = !anisotropy && active(&work.h0.minimum, i, j, r2, basis.intcut);
                    if nactive || hactive {
                        mask |= 1u32 << (li * nr + lj);
                    }
                }
            }
            push_group(
                &mut groups,
                &mut total,
                [basis.ish_at[pair.jat], basis.ish_at[pair.iat]],
                pair.image,
                [
                    mask,
                    u32n(nr)?,
                    if anisotropy { 16 } else { 7 },
                    (pair.multiplicity as f32).to_bits(),
                ],
            )?;
        }
        for atom in 0..structure.natoms {
            let n = basis.nsh_at[atom];
            let mut mask = 0u32;
            for li in 0..n {
                for lj in 0..if anisotropy { li + 1 } else { n } {
                    mask |= 1u32 << (li * n + lj);
                }
            }
            push_group(
                &mut groups,
                &mut total,
                [basis.ish_at[atom]; 2],
                [0; 3],
                [mask, u32n(n)?, if anisotropy { 16 } else { 2 | 8 }, 0],
            )?;
        }
        let group_buffer = build.storage("H0 response shell-image groups", &groups)?;
        for first in (0..total).step_by(work.capacity) {
            let count = (total - first).min(work.capacity);
            work.flush(build, &group_buffer, groups.len(), first, count, anisotropy)?;
        }
    }
    let params = build.uniform("H0 response onsite parameters", &work.params(basis.nsh)?);
    let records = build.output::<[f32; 40]>("H0 response onsite records", basis.nsh)?;
    let status = build.status.clone();
    build.invocations(
        "gxtb_response_h0_onsite_main",
        &[
            (0, &params),
            (1, &work.atoms),
            (2, &work.shells),
            (4, input),
            (7, &records),
            (8, &status),
        ],
        basis.nsh,
    )?;
    let mut routes = vec![Vec::new(); rows.len];
    for shell in 0..basis.nsh {
        routes[rows.post_cn + basis.sh2at[shell]].push(u32n(40 * shell + 24)?);
    }
    build.gather(&routes, product(basis.nsh, 40)?, &records, output, true)?;
    #[cfg(test)]
    eprintln!(
        "DIRECT_H0_PLAN shells={} normal_primitives={} h0_primitives={} stages={}",
        basis.nsh,
        work.normal.nprim,
        work.h0.nprim,
        build.steps.len() - initial_steps
    );
    let _ = initial_steps;
    Ok(())
}
fn push_group(
    groups: &mut Vec<H0Group>,
    total: &mut usize,
    shells: [usize; 2],
    image: [i32; 3],
    data: [u32; 4],
) -> Result<()> {
    let count = data[0].count_ones() as usize;
    if count == 0 {
        return Ok(());
    }
    let first = *total;
    *total = total
        .checked_add(count)
        .filter(|&n| n <= u32::MAX as usize)
        .ok_or_else(|| Error::InvalidInput("H0 topology ordinal overflow".into()))?;
    groups.push(H0Group {
        ranges: [
            u32n(shells[0])?,
            u32n(shells[1])?,
            u32n(first)?,
            u32n(*total)?,
        ],
        image: [image[0], image[1], image[2], 0],
        data,
    });
    Ok(())
}
fn active(minimum: &[f64], i: usize, j: usize, r2: f64, intcut: f64) -> bool {
    let a = minimum[i];
    let b = minimum[j];
    r2 * (a * b / (a + b)) <= intcut
}
fn prepare_basis(
    build: &mut Recorder<'_>,
    structure: &Structure,
    basis: &BasisSet,
    is_h0: bool,
    atoms: &wgpu::Buffer,
) -> Result<BasisBuffers> {
    let table = gxtb_qvszp_basis_table();
    let nat = structure.natoms;
    let mut shell_data = Vec::with_capacity(basis.nsh);
    let mut integral_shells = Vec::with_capacity(basis.nsh);
    let mut primitives = Vec::new();
    let mut minimum = Vec::new();
    for atom in 0..nat {
        let z = usize::from(structure.elements[atom].atomic_number());
        let descriptors = if is_h0 {
            table.gxtb_h0_element_shell_descriptors(z)?
        } else {
            table.gxtb_element_shell_descriptors(z)?
        };
        if descriptors.len() != basis.nsh_at[atom] || shell_data.len() != basis.ish_at[atom] {
            return Err(Error::InvalidInput(
                "direct q-vSZP shell layout mismatch".into(),
            ));
        }
        for descriptor in descriptors {
            let l = descriptor.angular;
            let count = descriptor.primitives.len();
            let first = primitives.len();
            if l > 3 || count == 0 {
                return Err(Error::InvalidInput(
                    "unsupported direct q-vSZP primitives".into(),
                ));
            }
            minimum.push(
                descriptor
                    .primitives
                    .iter()
                    .map(|p| p.exponent)
                    .fold(f64::INFINITY, f64::min),
            );
            shell_data.push([u32n(first)?, u32n(count)?, u32n(l)?, u32n(atom)?]);
            integral_shells.push([u32n(atom)?, u32n(first)?, u32n(count)?, u32n(l)?]);
            for p in descriptor.primitives {
                primitives.push([
                    p.exponent as f32,
                    p.base_coefficient as f32,
                    p.charge_coefficient as f32,
                    0.0,
                ]);
            }
        }
    }
    if primitives.iter().flatten().any(|x| !x.is_finite()) || primitives.iter().any(|p| p[0] <= 0.0)
    {
        return Err(Error::InvalidInput(
            "nonfinite direct q-vSZP source table".into(),
        ));
    }
    let count = primitives.len();
    let nsh = shell_data.len();
    let params = build.uniform(
        "H0 response primitive parameters",
        &[u32n(nat)?, u32n(nsh)?, u32n(count)?, 0],
    );
    let shells = build.storage("H0 response primitive shell inputs", &shell_data)?;
    let raw = build.storage("H0 response raw primitive tables", &primitives)?;
    let shell_output = build.output::<[f32; 4]>("H0 response shell normalization", nsh)?;
    let normalized = build.output::<[f32; 4]>("H0 response normalized primitives", count)?;
    build.invocations(
        "gxtb_qvszp_shell_prepare_main",
        &[
            (0, &params),
            (1, atoms),
            (2, &shells),
            (3, &raw),
            (4, &shell_output),
            (5, &normalized),
        ],
        nsh,
    )?;
    Ok(BasisBuffers {
        shells: build.storage("H0 response integral shell layout", &integral_shells)?,
        primitives: normalized,
        nprim: count,
        minimum,
    })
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
                u32n(self.scaled_stride)?,
            ],
            cell: self.cell,
        })
    }
    fn integrate(
        &self,
        build: &mut Recorder<'_>,
        basis: &BasisBuffers,
        intcut: f64,
        count: usize,
    ) -> Result<()> {
        let status = build.status.clone();
        let pairs = &self.pairs;
        let jets = &self.normal_jets;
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
                        self.cartesian_stride as f32,
                        self.spherical_stride as f32,
                        0.0,
                    ],
                    cell: self.cell,
                },
            );
            let bindings = [
                (0, &params),
                (1, &self.positions),
                (2, &basis.shells),
                (3, &basis.primitives),
                (4, &pairs),
                (5, &self.cartesian),
                (6, jets),
                (7, &status),
            ];
            build.workgroups("gxtb_response_integral_cartesian_main", &bindings, count)?;
            build.workgroups("gxtb_response_integral_spherical_main", &bindings, count)?;
        }
        Ok(())
    }
    fn flush(
        &self,
        build: &mut Recorder<'_>,
        groups: &wgpu::Buffer,
        group_count: usize,
        first: usize,
        count: usize,
        anisotropy: bool,
    ) -> Result<()> {
        let status = build.status.clone();
        let pairs = &self.pairs;
        let topology = build.uniform(
            "H0 response topology window",
            &[
                u32n(first)?,
                u32n(count)?,
                u32n(group_count)?,
                u32n(self.basis.nsh)?,
            ],
        );
        build.invocations(
            "gxtb_response_h0_topology_main",
            &[
                (0, &topology),
                (1, groups),
                (2, &self.hscales),
                (3, pairs),
                (4, &status),
            ],
            count,
        )?;
        if !anisotropy {
            self.integrate(build, &self.h0, self.basis.intcut, count)?;
            let params = build.uniform(
                "H0 response diatomic parameters",
                &GeometryParams {
                    counts: [
                        u32n(count)?,
                        u32n(self.basis.nsh)?,
                        u32n(self.rows.nat)?,
                        u32n(self.scaled_stride)?,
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
                    (3, &pairs),
                    (4, &self.normal_jets),
                    (5, &self.scaled),
                    (6, &status),
                ],
                count,
            )?;
        }
        self.integrate(build, &self.normal, self.normal_basis.intcut, count)?;
        let params = build.uniform("H0 response contraction parameters", &self.params(count)?);
        build.workgroups(
            "gxtb_response_h0_contract_main",
            &[
                (0, &params),
                (1, &self.atoms),
                (2, &self.shells),
                (3, &pairs),
                (4, self.input),
                (5, &self.normal_jets),
                (6, &self.scaled),
                (7, &self.records),
                (8, &status),
            ],
            count,
        )?;
        let gather_params = build.uniform(
            "H0 response endpoint gather parameters",
            &[
                [u32n(count)?, u32n(self.basis.nsh)?, u32n(self.rows.nat)?, 0],
                [
                    u32n(self.rows.post_gradient)?,
                    u32n(self.rows.post_sigma)?,
                    u32n(self.rows.post_cn)?,
                    u32n(self.rows.normal_qeff)?,
                ],
                [
                    u32n(self.rows.h0_qeff)?,
                    u32n(self.rows.anisotropy_adjoint)?,
                    0,
                    0,
                ],
            ],
        );
        build.workgroups(
            "gxtb_response_h0_gather_main",
            &[
                (0, &gather_params),
                (1, &self.shells),
                (2, &pairs),
                (3, &self.records),
                (4, self.output),
                (5, &status),
            ],
            self.rows.nat + 3,
        )?;
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn direct_h0_workspace_budget_covers_all_supported_angular_orders() {
    for l in 0..=3 {
        let nc = (l + 1) * (l + 2) / 2;
        let ns = 2 * l + 1;
        let n = batch_capacity(nc, ns, 128 * 1024 * 1024).unwrap();
        let bytes = n * ((19 * (nc * nc + ns * ns) + ns * ns) * 32 + 160 + 32);
        assert!(n >= 64 && n <= MAX_BATCH && bytes <= WORKSPACE_BUDGET);
    }
    assert!(batch_capacity(10, 7, 1).is_err());
}
