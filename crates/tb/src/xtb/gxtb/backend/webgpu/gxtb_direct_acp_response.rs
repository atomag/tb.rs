//! SI78/80 periodic ACP response, with bounded device integral-derivative tiles.
use super::*;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    counts: [u32; 4],
    layout: [u32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IntegralParams {
    counts: [u32; 4],
    values: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pair {
    info: [u32; 4],
    image_scale: [i32; 4],
}

pub(super) fn append(
    build: &mut Recorder<'_>,
    structure: &Structure,
    prepared: &PreparedSystem,
    resident: &super::super::gxtb_acp_pipeline::PeriodicAcp,
    sources: Sources,
    input: &wgpu::Buffer,
    rows: Rows,
    output: &wgpu::Buffer,
    cell: [[f32; 4]; 3],
) -> Result<()> {
    let basis = &prepared.acp_basis;
    let shells = &resident.response_shells;
    let owners = &resident.owners;
    let primitive = resident.prepared_primitives.size() as usize / 16;
    let aux = resident.weights.size() as usize / 16;
    let n = basis.nao;
    let naux = aux;
    let projected = build.output::<f32>("ACP density projection", product(n, naux)?)?;
    let params = build.uniform(
        "ACP projection parameters",
        &Params {
            counts: [u32n(n)?, u32n(naux)?, 0, 0],
            layout: [u32n(sources.density)?, 0, 0, 0],
            cell,
        },
    );
    build.invocations(
        "gxtb_response_acp_project_main",
        &[
            (0, &params),
            (1, input),
            (2, &resident.overlap),
            (4, &projected),
        ],
        product(n, naux)?,
    )?;
    let shell_buffer = build.storage("ACP derivative shells", shells)?;
    let owner_buffer = build.storage("ACP derivative AO owners", owners)?;
    let maximum = shells.iter().map(|s| s[3] as usize).max().unwrap_or(0);
    if maximum > 3 {
        return Err(Error::InvalidInput(
            "GPU ACP response supports s/p/d/f shells".into(),
        ));
    }
    let cart_stride = 19 * ((maximum + 1) * (maximum + 2) / 2).pow(2);
    let sph_stride = 19 * (2 * maximum + 1).pow(2);
    let capacity = h0_response::batch_capacity((maximum+1)*(maximum+2)/2,2*maximum+1,build.context.device.limits().max_storage_buffer_binding_size as usize)?;
    let cart = build.output::<[f32; 8]>("ACP Cartesian derivative tile", capacity * cart_stride)?;
    let jets = build.output::<[f32; 8]>("ACP spherical derivative tile", capacity * sph_stride)?;
    let records = build.output::<[f32; 32]>("ACP derivative records", capacity)?;
    let inverse = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("ACP response needs cell".into()))?
        .vectors
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("singular ACP cell".into()))?;
    let status = build.status.clone();
    let lattice=&structure.lattice.as_ref().unwrap().vectors;
    let mut indices=Vec::with_capacity(resident.images.len());
    for &translation in &resident.images {
        let image=integer_image(&inverse,translation)?;
        indices.push([-image[0],-image[1],-image[2]]);
    }
    let mut domain=image_directory::Domain::new(lattice,indices)?;
    for projector in basis.nsh..shells.len() {
        for shell in 0..basis.nsh {
            let support=basis.intcut*(resident.minimum[shell].recip()+resident.minimum[projector].recip())*(1.0+1e-5);
            domain.push([shell,projector],[shells[shell][0] as usize,shells[projector][0] as usize],0.0,support,0,0.0,0.0,false)?;
        }
    }
    let directory=domain.record(build,&resident.geometry,structure.natoms)?;
    let pairs=build.output::<Pair>("ACP derivative pair window",capacity)?;
    for first in (0..domain.extent).step_by(capacity) {
        let count=(domain.extent-first).min(capacity);
        directory.window(build,first,count,&pairs)?;
        let ip = build.uniform(
            "ACP integral parameters",
            &IntegralParams {
                counts: [
                    u32n(count)?,
                    u32n(shells.len())?,
                    u32n(structure.natoms)?,
                    u32n(primitive)?,
                ],
                values: [
                    basis.intcut as f32,
                    cart_stride as f32,
                    sph_stride as f32,
                    0.0,
                ],
                cell,
            },
        );
        let bindings = [
            (0, &ip),
            (1, &resident.positions),
            (2, &shell_buffer),
            (3, &resident.prepared_primitives),
            (4, &pairs),
            (5, &cart),
            (6, &jets),
            (7, &status),
        ];
        build.workgroups(
            "gxtb_response_integral_cartesian_main",
            &bindings,
            count,
        )?;
        build.workgroups(
            "gxtb_response_integral_spherical_main",
            &bindings,
            count,
        )?;
        let cp = build.uniform(
            "ACP contraction parameters",
            &Params {
                counts: [u32n(n)?, u32n(naux)?, u32n(count)?, u32n(sph_stride)?],
                layout: [0; 4],
                cell,
            },
        );
        build.invocations(
            "gxtb_response_acp_contract_main",
            &[
                (0, &cp),
                (3, &resident.weights),
                (4, &projected),
                (5, &jets),
                (6, &pairs),
                (7, &owner_buffer),
                (8, &resident.positions),
                (9, &records),
            ],
            count,
        )?;
        let mut routes = vec![Vec::new(); rows.len];
        for k in 0..count {
            let [i,j]=domain.owners(first+k);
            let base = u32n(k * 32)?;
            for a in 0..3 {
                routes[rows.post_gradient + 3 * i + a].push(base + a as u32);
                routes[rows.post_gradient + 3 * j + a].push(base + 4 + a as u32);
                for b in 0..3 {
                    routes[rows.post_sigma + 3 * a + b].push(base + 12 + (4 * a + b) as u32);
                }
            }
            routes[rows.post_cn + j].push(base + 25);
            routes[rows.normal_qeff + i].push(base + 28);
        }
        build.gather(&routes, count * 32, &records, output, true)?;
    }
    Ok(())
}

