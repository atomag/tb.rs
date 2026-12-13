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
    scratch: &h0_response::Scratch,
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
    let capacity = scratch.acp_capacity;
    let status = build.status.clone();
    let (extent, periodic) = if structure.periodic == mctc::io::PeriodicBoundary::None {
        (product(basis.nsh, shells.len() - basis.nsh)?, None)
    } else {
        let lattice = &structure.lattice.as_ref()
            .ok_or_else(|| Error::InvalidInput("ACP response needs cell".into()))?.vectors;
        let inverse = lattice.try_inverse()
            .ok_or_else(|| Error::InvalidInput("singular ACP cell".into()))?;
        let mut indices = Vec::with_capacity(resident.images.len());
        for &translation in &resident.images {
            let image = integer_image(&inverse, translation)?;
            indices.push([-image[0], -image[1], -image[2]]);
        }
        let mut domain = image_directory::Domain::new(lattice, indices)?;
        for projector in basis.nsh..shells.len() {
            for shell in 0..basis.nsh {
                let support = basis.intcut * (resident.minimum[shell].recip()
                    + resident.minimum[projector].recip()) * (1.0 + 1e-5);
                domain.push([shell, projector], [shells[shell][0] as usize, shells[projector][0] as usize],
                    0.0, support, 0, 0.0, 0.0, false)?;
            }
        }
        let directory = domain.record(build, &resident.geometry, structure.natoms)?;
        (domain.extent, Some((domain, directory)))
    };
    let pairs = &scratch.window.pairs;
    for first in (0..extent).step_by(capacity) {
        let count = (extent - first).min(capacity);
        if let Some((_, directory)) = &periodic {
            directory.window(build, first, count, pairs)?;
        } else {
            let shape = build.uniform("finite ACP pair window",
                &[u32n(first)?, u32n(count)?, u32n(basis.nsh)?, 0]);
            build.invocations("gxtb_finite_acp_window_main", &[
                (7, &owner_buffer), (10, &shape), (11, pairs), (12, &resident.geometry),
            ], count)?;
        }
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
                    scratch.acp_cart as f32,
                    scratch.acp_sph as f32,
                    3.0,
                ],
                cell,
            },
        );
        let bindings = [
            (0, &ip),
            (1, &resident.positions),
            (2, &shell_buffer),
            (3, &resident.prepared_primitives),
            (4, pairs),
            (5, &scratch.cartesian),
            (6, &scratch.spherical),
            (7, &status),
        ];
        build.invocations(
            "gxtb_response_integral_cartesian_packed_main",
            &bindings,
            product(count, scratch.acp_cart)?,
        )?;
        build.invocations(
            "gxtb_response_integral_spherical_packed_main",
            &bindings,
            product(count, scratch.acp_sph)?,
        )?;
        let cp = build.uniform(
            "ACP contraction parameters",
            &Params {
                counts: [u32n(n)?, u32n(naux)?, u32n(count)?, u32n(scratch.acp_sph)?],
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
                (5, &scratch.spherical),
                (6, pairs),
                (7, &owner_buffer),
                (8, &resident.positions),
                (9, &scratch.window.records),
            ],
            count,
        )?;
        endpoints::gather(build, &scratch.window, rows, output, first, count, true,
            periodic.as_ref().map(|(domain, _)| domain))?;
    }
    Ok(())
}

