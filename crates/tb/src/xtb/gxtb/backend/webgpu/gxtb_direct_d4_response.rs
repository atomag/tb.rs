//! Device D4 response with bounded records and compact integer image domains.
use super::*;
use crate::disp::d4::GxtbD4SRevResidentF32;
use crate::periodic_pair::lattice_images_for_structure_cutoff;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Species {
    references: [u32; 4],
    charge: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Group {
    // i,j,k,first ordinal. A sentinel supplies the last group's end.
    owners_start: [u32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DomainParams {
    counts: [u32; 4],
    extent: [u32; 4],
    parameters: [[f32; 4]; 4],
}
const RECORD_BATCH: usize = 4096;

pub(super) fn append(
    build: &mut Recorder<'_>,
    structure: &Structure,
    input: &GxtbD4SRevResidentF32,
    atoms: &wgpu::Buffer,
    cell: [[f32; 4]; 3],
    rows: Rows,
    output: &wgpu::Buffer,
) -> Result<()> {
    let nat = structure.natoms;
    let species_count = input.direct_species.len();
    let reference_count = input.direct_references.len();
    let max_refs = input.direct_max_reference_count as usize;
    if species_count == 0
        || max_refs == 0
        || reference_count == 0
        || input.direct_species_charge.len() != species_count
        || input.direct_atom_species.len() != nat
        || input.direct_wf.len() != product(species_count, species_count)?
        || input.direct_reference_c6.len() != product(reference_count, reference_count)?
        || input
            .direct_atom_species
            .iter()
            .any(|&i| i as usize >= species_count)
    {
        return Err(Error::InvalidInput(
            "inconsistent direct D4 reference tables".into(),
        ));
    }
    let species = input
        .direct_species
        .iter()
        .zip(&input.direct_species_charge)
        .map(|(&references, &charge)| Species { references, charge })
        .collect::<Vec<_>>();
    let mut table = input
        .direct_references
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    let wf_start = table.len();
    table.extend_from_slice(&input.direct_wf);
    let c6_start = table.len();
    table.extend_from_slice(&input.direct_reference_c6);
    let params = build.uniform(
        "D4 response reference parameters",
        &[
            [
                u32n(nat)?,
                u32n(species_count)?,
                u32n(max_refs)?,
                u32n(reference_count)?,
            ],
            [0, u32n(wf_start)?, u32n(c6_start)?, 0],
        ],
    );
    let owners = build.storage("D4 response species ownership", &input.direct_atom_species)?;
    let species = build.storage("D4 response species parameters", &species)?;
    let table = build.storage("D4 response immutable reference table", &table)?;
    let weights = build.output::<[f32; 2]>(
        "D4 response reference weights",
        product(product(nat, species_count)?, max_refs)?,
    )?;
    let factors = build.output::<[f32; 4]>("D4 response pair factors", product(nat, nat)?)?;
    let status = build.status.clone();
    let bindings = [
        (0, &params),
        (1, atoms),
        (2, &owners),
        (3, &species),
        (4, &table),
        (5, &weights),
        (6, &factors),
        (7, &status),
    ];
    build.invocations(
        "gxtb_response_d4_weights_main",
        &bindings,
        product(nat, species_count)?,
    )?;
    build.invocations("gxtb_response_d4_c6_main", &bindings, product(nat, nat)?)?;
    let records = build.output::<[f32; 32]>("D4 response bounded records", RECORD_BATCH)?;
    let task_buffer = build.output::<GeometryTask>("D4 response bounded tasks", RECORD_BATCH)?;
    for (arity, entry) in [
        (2, "gxtb_response_d4_pair_main"),
        (3, "gxtb_response_d4_atm_main"),
    ] {
        if arity == 3 && input.direct_atm_damping[2] == 0.0 {
            continue;
        }
        let radius = input.direct_cutoffs[arity - 2] as f64;
        let (groups, images, pair_ranges) = domain(structure, radius, arity)?;
        let group_count = groups.len() - 1;
        let total = groups[group_count].owners_start[3] as usize;
        let groups_buffer = build.storage("D4 response compact product groups", &groups)?;
        let images_buffer = build.storage("D4 response neighboring integer images", &images)?;
        let pair_ranges = build.storage("D4 response shared pair-image ranges", &pair_ranges)?;
        let mut atom_refs = vec![Vec::<u32>::new(); nat];
        for (group_index, group) in groups[..group_count].iter().enumerate() {
            let packed_group = u32n(group_index)?
                .checked_mul(4)
                .ok_or_else(|| Error::InvalidInput("D4 group incidence overflow".into()))?;
            for endpoint in 0..arity {
                atom_refs[group.owners_start[endpoint] as usize]
                    .push(packed_group | u32n(endpoint)?);
            }
        }
        let mut atom_offsets = Vec::with_capacity(nat + 1);
        let mut group_refs = Vec::new();
        atom_offsets.push(0u32);
        for refs in atom_refs {
            group_refs.extend(refs);
            atom_offsets.push(u32n(group_refs.len())?);
        }
        let atom_offsets = build.storage("D4 response atom group offsets", &atom_offsets)?;
        let group_refs = build.storage("D4 response atom group refs", &group_refs)?;
        let parameters = [
            input.direct_pair_damping,
            input.direct_atm_damping,
            [
                input.atm_screening[3],
                input.direct_cutoffs[arity],
                0.0,
                0.0,
            ],
            [radius as f32, 0.0, 0.0, 0.0],
        ];
        for first in (0..total).step_by(RECORD_BATCH) {
            let count = (total - first).min(RECORD_BATCH);
            let params = build.uniform(
                "D4 response task window",
                &DomainParams {
                    counts: [u32n(first)?, u32n(count)?, u32n(group_count)?, u32n(arity)?],
                    extent: [u32n(nat)?, 0, 0, 0],
                    parameters,
                },
            );
            build.invocations(
                "gxtb_response_d4_topology_main",
                &[
                    (0, &params),
                    (1, &groups_buffer),
                    (2, &images_buffer),
                    (3, &task_buffer),
                    (4, &status),
                    (5, &pair_ranges),
                ],
                count,
            )?;
            let params = build.uniform(
                "D4 response batch parameters",
                &GeometryParams {
                    counts: [u32n(count)?, u32n(nat)?, 0, 0],
                    cell,
                },
            );
            build.invocations(
                entry,
                &[
                    (0, &params),
                    (1, atoms),
                    (2, &task_buffer),
                    (3, &records),
                    (4, &status),
                    (5, &factors),
                    // Dense revD4 factors (counts.z=0) do not read the compact
                    // reference-table binding, but the shared shader declares it.
                    (6, &factors),
                ],
                count,
            )?;
            let params = build.uniform(
                "D4 response group gather parameters",
                &[
                    [
                        u32n(nat)?,
                        u32n(count)?,
                        u32n(rows.pre_gradient)?,
                        u32n(rows.d4_cn)?,
                    ],
                    [u32n(first)?, u32n(group_count)?, u32n(arity)?, 0],
                ],
            );
            build.workgroups(
                "gxtb_response_d4_group_gather_main",
                &[
                    (0, &params),
                    (1, &atom_offsets),
                    (2, &group_refs),
                    (3, &groups_buffer),
                    (4, &records),
                    (5, output),
                    (6, &status),
                ],
                nat,
            )?;
            // Pair and ATM records already contain dE/d(affine strain),
            // including translated self images. Reduce each record once.
            let sigma_params = build.uniform(
                "D4 response sigma gather parameters",
                &[u32n(count)?, u32n(rows.post_sigma)?, 0, 0],
            );
            build.workgroups(
                "gxtb_response_cn_sigma_main",
                &[(0, &sigma_params), (1, &records), (2, output), (3, &status)],
                3,
            )?;
        }
    }
    Ok(())
}
fn domain(
    structure: &Structure,
    radius: f64,
    arity: usize,
) -> Result<(Vec<Group>, Vec<[i32; 4]>, Vec<[u32; 2]>)> {
    let nat = structure.natoms;
    let lattice = &structure.lattice.as_ref().expect("validated cell").vectors;
    let image_list = lattice_images_for_structure_cutoff(structure, radius)?;
    let translations = image_list
        .iter()
        .map(|i| lattice * Vector3::new(i[0] as f64, i[1] as f64, i[2] as f64))
        .collect::<Vec<_>>();
    let mut offsets = vec![[0_usize; 2]; product(nat, nat)?];
    let mut images = Vec::new();
    let mut image_domains = std::collections::HashMap::<Vec<[i32; 4]>, usize>::new();
    for i in 0..nat {
        for j in 0..=i {
            let mut domain = Vec::new();
            for (index, &image) in image_list.iter().enumerate() {
                let r2 = (structure.positions[i] - structure.positions[j] - translations[index])
                    .norm_squared();
                if r2 >= f64::EPSILON && r2 <= radius * radius {
                    domain.push([image[0], image[1], image[2], 0]);
                }
            }
            let count = domain.len();
            let first = if let Some(&first) = image_domains.get(&domain) {
                first
            } else {
                let first = images.len();
                images.extend_from_slice(&domain);
                image_domains.insert(domain, first);
                first
            };
            offsets[i * nat + j] = [first, count];
        }
    }
    let mut groups = Vec::new();
    let mut total = 0_usize;
    for i in 0..nat {
        for j in 0..=i {
            let [_, jcount] = offsets[i * nat + j];
            if jcount == 0 {
                continue;
            }
            let partners = if arity == 2 { 0..1 } else { 0..j + 1 };
            for k in partners {
                let [_, kcount] = if arity == 2 {
                    [0, 1]
                } else {
                    offsets[i * nat + k]
                };
                if kcount == 0 || (arity == 3 && offsets[j * nat + k][1] == 0) {
                    continue;
                }
                let first = total;
                total = total
                    .checked_add(product(jcount, kcount)?)
                    .ok_or_else(|| Error::InvalidInput("D4 task domain overflow".into()))?;
                groups.push(Group {
                    owners_start: [u32n(i)?, u32n(j)?, u32n(k)?, u32n(first)?],
                });
            }
        }
    }
    groups.push(Group {
        owners_start: [0, 0, 0, u32n(total)?],
    });
    let pair_ranges = offsets
        .into_iter()
        .map(|[first, count]| Ok([u32n(first)?, u32n(count)?]))
        .collect::<Result<Vec<_>>>()?;
    Ok((groups, images, pair_ranges))
}
