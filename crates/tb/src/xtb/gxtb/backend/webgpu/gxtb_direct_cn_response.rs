//! Sparse image-based CN reverse contractions; explicit Jacobians are absent.
//! Pair/image domains stay compact on the host; bounded task/record windows are
//! expanded and reduced on the device so no storage binding scales with N² images.
use super::*;
use crate::periodic_pair::lattice_images_for_structure_cutoff;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CnGroup {
    owners_start: [u32; 4], // i,j,0,first ordinal
    end_offsets: [u32; 4],  // end ordinal,image first,image count,0
    parameters: [f32; 4],   // reference radius, steepness, wi, wj
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CnWindowParams {
    counts: [u32; 4], // first,count,group count,0
    values: [f32; 4], // cutoff,0,0,0
}

const RECORD_BATCH: usize = 4096;

pub(super) fn append(
    build: &mut Recorder<'_>,
    structure: &Structure,
    prepared: &PreparedSystem,
    positions: &wgpu::Buffer,
    cell: [[f32; 4]; 3],
    rows: Rows,
    output: &wgpu::Buffer,
) -> Result<()> {
    let nat = structure.natoms;
    let params = build.uniform(
        "CN response adjoint parameters",
        &[
            [u32n(nat)?, u32n(rows.len)?, 0, 0],
            [
                u32n(rows.pre_cn)?,
                u32n(rows.post_cn)?,
                u32n(rows.d4_cn)?,
                0,
            ],
        ],
    );
    let atoms = build.output::<GeometryAtom>("CN response device adjoints", nat)?;
    let status = build.status.clone();
    build.invocations(
        "gxtb_response_adjoint_pack_main",
        &[
            (0, &params),
            (1, output),
            (2, positions),
            (3, &atoms),
            (4, &status),
        ],
        nat,
    )?;

    let inverse = structure
        .lattice
        .as_ref()
        .expect("validated lattice")
        .vectors
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("singular CN response cell".into()))?;
    let internal_candidates = prepared
        .state
        .translations()
        .rows()
        .into_iter()
        .map(|v| integer_image(&inverse, [v[0], v[1], v[2]]))
        .collect::<Result<Vec<_>>>()?;
    let d4_candidates = lattice_images_for_structure_cutoff(structure, 30.0)?
        .iter()
        .map(|i| [i[0], i[1], i[2], 0])
        .collect::<Vec<_>>();

    let internal_radii = structure
        .elements
        .iter()
        .map(|e| {
            let z = usize::from(e.atomic_number());
            crate::xtb::gxtb_xtb_param_data::CN_RCOV[z - 1]
        })
        .collect::<Vec<_>>();
    let d4_radii = structure
        .elements
        .iter()
        .map(|e| (4.0 / 3.0) * mctc::data::covalent_radius_full(usize::from(e.atomic_number())))
        .collect::<Vec<_>>();

    // pre_cn and post_cn use the same maintained internal-CN geometry domain.
    // D4 has its own erf-count radii/cutoff.
    let (internal_groups, internal_images) = domain(
        structure,
        &internal_candidates,
        &internal_radii,
        25.0,
        2.068,
    )?;
    let (d4_groups, d4_images) = domain(structure, &d4_candidates, &d4_radii, 30.0, 7.5)?;
    let internal_groups_buffer =
        build.storage("CN response internal compact groups", &internal_groups)?;
    let internal_images_buffer =
        build.storage("CN response internal compact images", &internal_images)?;
    let d4_groups_buffer = build.storage("CN response D4 compact groups", &d4_groups)?;
    let d4_images_buffer = build.storage("CN response D4 compact images", &d4_images)?;

    // Reused bounded workspaces keep every storage binding comfortably below
    // WebGPU's max_storage_buffer_binding_size, independent of total domain size.
    let tasks = build.output::<GeometryTask>("CN response bounded tasks", RECORD_BATCH)?;
    let records = build.output::<[f32; 32]>("CN response bounded records", RECORD_BATCH)?;

    for channel in 0..3u32 {
        let (groups, groups_buffer, images_buffer, radius) = if channel == 2 {
            (&d4_groups, &d4_groups_buffer, &d4_images_buffer, 30.0_f32)
        } else {
            (
                &internal_groups,
                &internal_groups_buffer,
                &internal_images_buffer,
                25.0_f32,
            )
        };
        let total = groups
            .last()
            .map_or(0, |group| group.end_offsets[0] as usize);
        if total == 0 {
            continue;
        }
        let gradient_base = if channel == 1 {
            rows.post_gradient
        } else {
            rows.pre_gradient
        };
        let cn_base = match channel {
            0 => rows.pre_cn,
            1 => rows.post_cn,
            _ => rows.d4_cn,
        };
        let mut group_head = 0usize;

        for first in (0..total).step_by(RECORD_BATCH) {
            let count = (total - first).min(RECORD_BATCH);
            let topology_params = build.uniform(
                "CN response task window",
                &CnWindowParams {
                    counts: [u32n(first)?, u32n(count)?, u32n(groups.len())?, 0],
                    values: [radius, 0.0, 0.0, 0.0],
                },
            );
            build.invocations(
                "gxtb_response_cn_topology_main",
                &[
                    (0, &topology_params),
                    (1, groups_buffer),
                    (2, images_buffer),
                    (3, &tasks),
                    (4, &status),
                ],
                count,
            )?;
            let response_params = build.uniform(
                "CN response geometry window",
                &GeometryParams {
                    counts: [u32n(count)?, u32n(nat)?, channel, 0],
                    cell,
                },
            );
            build.invocations(
                "gxtb_response_cn_reverse_main",
                &[
                    (0, &response_params),
                    (1, &atoms),
                    (2, &tasks),
                    (3, &records),
                    (4, &status),
                ],
                count,
            )?;

            while groups[group_head].end_offsets[0] as usize <= first {
                group_head += 1;
            }
            let mut ranges = vec![Vec::<[u32; 4]>::new(); nat];
            for group in groups[group_head..]
                .iter()
                .take_while(|group| (group.owners_start[3] as usize) < first + count)
            {
                let lo = (group.owners_start[3] as usize).max(first) - first;
                let hi = (group.end_offsets[0] as usize).min(first + count) - first;
                for endpoint in 0..2usize {
                    ranges[group.owners_start[endpoint] as usize].push([
                        u32n(lo)?,
                        u32n(hi - lo)?,
                        u32n(endpoint)?,
                        0,
                    ]);
                }
            }
            let mut offsets = Vec::with_capacity(nat + 1);
            let mut intervals = Vec::new();
            offsets.push(0u32);
            for range in ranges {
                intervals.extend(range);
                offsets.push(u32n(intervals.len())?);
            }
            let gather_params = build.uniform(
                "CN response endpoint gather parameters",
                &[
                    [
                        u32n(nat)?,
                        u32n(count)?,
                        u32n(gradient_base)?,
                        u32n(cn_base)?,
                    ],
                    [0; 4],
                ],
            );
            let offsets = build.storage("CN response endpoint range offsets", &offsets)?;
            let intervals = build.storage("CN response endpoint intervals", &intervals)?;
            build.workgroups(
                "gxtb_response_d4_gather_main",
                &[
                    (0, &gather_params),
                    (1, &offsets),
                    (2, &intervals),
                    (3, &records),
                    (4, output),
                    (5, &status),
                ],
                nat,
            )?;

            // Internal pre/post and D4 CN all carry physical image virials.
            {
                let sigma_params = build.uniform(
                    "CN response sigma gather parameters",
                    &[u32n(count)?, u32n(rows.post_sigma)?, 0, 0],
                );
                build.workgroups(
                    "gxtb_response_cn_sigma_main",
                    &[(0, &sigma_params), (1, &records), (2, output), (3, &status)],
                    3,
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn append_windowed_domain(
    build: &mut Recorder<'_>,
    structure: &Structure,
    atoms: &wgpu::Buffer,
    cell: [[f32; 4]; 3],
    candidates: &[[i32; 4]],
    radii: &[f64],
    steepness: f32,
    cutoff: f64,
    adjoint_channel: u32,
    gradient_base: usize,
    cn_base: usize,
    sigma_base: Option<usize>,
    output: &wgpu::Buffer,
) -> Result<()> {
    let nat = structure.natoms;
    let (groups, images) = domain(structure, candidates, radii, cutoff, steepness)?;
    let total = groups
        .last()
        .map_or(0, |group| group.end_offsets[0] as usize);
    if total == 0 {
        return Ok(());
    }
    let groups_buffer = build.storage("CN response external compact groups", &groups)?;
    let images_buffer = build.storage("CN response external compact images", &images)?;
    let tasks = build.output::<GeometryTask>("CN response external bounded tasks", RECORD_BATCH)?;
    let records =
        build.output::<[f32; 32]>("CN response external bounded records", RECORD_BATCH)?;
    let status = build.status.clone();
    let mut group_head = 0usize;
    for first in (0..total).step_by(RECORD_BATCH) {
        let count = (total - first).min(RECORD_BATCH);
        let topology_params = build.uniform(
            "CN response external task window",
            &CnWindowParams {
                counts: [u32n(first)?, u32n(count)?, u32n(groups.len())?, 0],
                values: [cutoff as f32, 0.0, 0.0, 0.0],
            },
        );
        build.invocations(
            "gxtb_response_cn_topology_main",
            &[
                (0, &topology_params),
                (1, &groups_buffer),
                (2, &images_buffer),
                (3, &tasks),
                (4, &status),
            ],
            count,
        )?;
        let response_params = build.uniform(
            "CN response external geometry window",
            &GeometryParams {
                counts: [u32n(count)?, u32n(nat)?, adjoint_channel, 0],
                cell,
            },
        );
        build.invocations(
            "gxtb_response_cn_reverse_main",
            &[
                (0, &response_params),
                (1, atoms),
                (2, &tasks),
                (3, &records),
                (4, &status),
            ],
            count,
        )?;
        while groups[group_head].end_offsets[0] as usize <= first {
            group_head += 1;
        }
        let mut ranges = vec![Vec::<[u32; 4]>::new(); nat];
        for group in groups[group_head..]
            .iter()
            .take_while(|group| (group.owners_start[3] as usize) < first + count)
        {
            let lo = (group.owners_start[3] as usize).max(first) - first;
            let hi = (group.end_offsets[0] as usize).min(first + count) - first;
            for endpoint in 0..2usize {
                ranges[group.owners_start[endpoint] as usize].push([
                    u32n(lo)?,
                    u32n(hi - lo)?,
                    u32n(endpoint)?,
                    0,
                ]);
            }
        }
        let mut offsets = Vec::with_capacity(nat + 1);
        let mut intervals = Vec::new();
        offsets.push(0u32);
        for range in ranges {
            intervals.extend(range);
            offsets.push(u32n(intervals.len())?);
        }
        let gather_params = build.uniform(
            "CN response external endpoint gather parameters",
            &[
                [
                    u32n(nat)?,
                    u32n(count)?,
                    u32n(gradient_base)?,
                    u32n(cn_base)?,
                ],
                [0; 4],
            ],
        );
        let offsets = build.storage("CN response external endpoint offsets", &offsets)?;
        let intervals = build.storage("CN response external endpoint intervals", &intervals)?;
        build.workgroups(
            "gxtb_response_d4_gather_main",
            &[
                (0, &gather_params),
                (1, &offsets),
                (2, &intervals),
                (3, &records),
                (4, output),
                (5, &status),
            ],
            nat,
        )?;
        if let Some(sigma_base) = sigma_base {
            let sigma_params = build.uniform(
                "CN response external sigma gather parameters",
                &[u32n(count)?, u32n(sigma_base)?, 0, 0],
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
    candidates: &[[i32; 4]],
    radii: &[f64],
    cutoff: f64,
    steepness: f32,
) -> Result<(Vec<CnGroup>, Vec<[i32; 4]>)> {
    let nat = structure.natoms;
    if radii.len() != nat || !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(Error::InvalidInput(
            "invalid compact CN response domain".into(),
        ));
    }
    let mut groups = Vec::new();
    let mut images = Vec::new();
    // Equal ordered image domains share one immutable slice. In particular,
    // q-vSZP's complete caller-owned image list otherwise repeats for every pair.
    let mut image_domains = std::collections::HashMap::<Vec<[i32; 4]>, usize>::new();
    let mut total = 0usize;
    for i in 0..nat {
        for j in 0..=i {
            let domain = candidates
                .iter()
                .copied()
                .filter(|&image| within(structure, i, j, image, cutoff))
                .collect::<Vec<_>>();
            let image_count = domain.len();
            if image_count == 0 {
                continue;
            }
            let image_first = if let Some(&first) = image_domains.get(&domain) {
                first
            } else {
                let first = images.len();
                images.extend_from_slice(&domain);
                image_domains.insert(domain, first);
                first
            };
            let first = total;
            total = total
                .checked_add(image_count)
                .ok_or_else(|| Error::InvalidInput("CN response task domain overflow".into()))?;
            groups.push(CnGroup {
                owners_start: [u32n(i)?, u32n(j)?, 0, u32n(first)?],
                end_offsets: [u32n(total)?, u32n(image_first)?, u32n(image_count)?, 0],
                parameters: [
                    (radii[i] + radii[j]) as f32,
                    steepness,
                    1.0,
                    if i == j { 0.0 } else { 1.0 },
                ],
            });
        }
    }
    Ok((groups, images))
}
