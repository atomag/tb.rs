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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn periodic_gpu_acp_response_matches_cpu_and_geometry_fd() {
        use mctc::io::{Element, Lattice};
        use nalgebra::Point3;
        let s = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::origin(),
                Point3::new(1.8, 0.1, 0.0),
                Point3::new(-0.5, 1.7, 0.2),
            ],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(7.0, 0.3, 0.2, 0.0, 8.0, 0.4, 0.0, 0.0, 9.0)),
            mctc::io::PeriodicBoundary::Bulk,
        );
        let prepared = Model::from_gxtb_tables(&s)
            .unwrap()
            .prepare_pre_scf_components_with_gxtb_defaults(&s, 0.0)
            .unwrap();
        let basis = &prepared.acp_basis;
        let sources = Sources::new(basis.nao, basis.nsh, s.natoms, 0).unwrap();
        let rows = Rows::new(s.natoms).unwrap();
        let p = ndarray::Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
            if i == j {
                0.7
            } else {
                0.01 * ((i + j + 1) as f64).sin()
            }
        });
        let mut values = vec![[0.0_f32; 2]; sources.len];
        values[0][0] = 1.0;
        for ((i, j), v) in p.indexed_iter() {
            values[sources.p(i, j)][0] = *v as f32;
        }
        let context = WebGpuContext::request_blocking().unwrap();
        let input = context.create_storage("ACP test density", &values).unwrap();
        let output = context
            .create_output::<[f32; 2]>("ACP test response", rows.len)
            .unwrap();
        let mut build = Recorder::new(&context).unwrap();
        let cell = std::array::from_fn(|a| {
            [
                s.lattice.as_ref().unwrap().vectors[(0, a)] as f32,
                s.lattice.as_ref().unwrap().vectors[(1, a)] as f32,
                s.lattice.as_ref().unwrap().vectors[(2, a)] as f32,
                0.0,
            ]
        });
        let owner = context.prepare_periodic_one_electron_f32(
            &Model::from_gxtb_tables(&s).unwrap(), &s, &prepared.state, &prepared.h0_basis, basis,
        ).unwrap();
        let acp = &owner.periodic_geometry.as_ref().unwrap().acp;
        append(
            &mut build, &s, &prepared, acp, sources, &input, rows, &output, cell,
        )
        .unwrap();
        let graph = build.finish();
        let encoder = context.device.create_command_encoder(&Default::default());
        let encoder = graph.encode(&context, encoder);
        let actual = context
            .begin_readback_many(
                encoder,
                &[(&output, rows.len * 8), (&graph.status, 4)],
                "ACP derivative readback",
            )
            .unwrap()
            .wait_decode(|data| {
                assert_eq!(pod_slice_from_bytes::<u32>(data[1], 1, "status")?[0], 0);
                Ok(
                    pod_slice_from_bytes::<[f32; 2]>(data[0], rows.len, "ACP response")?
                        .iter()
                        .map(|v| v[0] as f64 + v[1] as f64)
                        .collect::<Vec<_>>(),
                )
            })
            .unwrap();
        let acp =
            crate::xtb::acp::AcpModel::new(crate::xtb::acp::AcpParameters::from_gxtb_tables())
                .unwrap();
        let cn = prepared.state.coordination_numbers().internal();
        let mesh = crate::xtb::gxtb::exchange::bloch::Mesh::new([1; 3]).unwrap();
        let derivatives = crate::xtb::qvszp::qvszp_descriptor_derivative_cgtos(
            &s,
            prepared.state.qvszp_effective_charges(),
            false,
        )
        .unwrap();
        let expected = acp
            .periodic_bloch_response_with_basis(
                &s,
                basis,
                cn,
                &mesh,
                &[p.mapv(|v| nalgebra::Complex::new(v, 0.0))],
                Some(&derivatives),
            )
            .unwrap();
        for a in 0..s.natoms {
            for c in 0..3 {
                assert!(
                    (actual[rows.post_gradient + 3 * a + c] - expected.gradient[[a, c]]).abs()
                        < 2e-6,
                    "ACP gradient"
                );
            }
            assert!(
                (actual[rows.post_cn + a] - expected.coordination_number_derivative[a]).abs()
                    < 2e-6,
                "ACP CN"
            );
            assert!(
                (actual[rows.normal_qeff + a] - expected.basis_coefficient_derivative[a]).abs()
                    < 2e-6,
                "ACP basis"
            );
        }
        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (actual[rows.post_sigma + 3 * a + b] - expected.deformation_derivative[[a, b]])
                        .abs()
                        < 3e-6,
                    "ACP strain"
                );
            }
        }
        let energy = |s: &Structure| {
            let h = acp
                .periodic_projector_source(s, basis, cn)
                .unwrap()
                .hamiltonian()
                .unwrap();
            h.iter().zip(&p).map(|(h, p)| h * p).sum::<f64>()
        };
        let mut plus = s.clone();
        let mut minus = s.clone();
        plus.positions[1].x += 1e-4;
        minus.positions[1].x -= 1e-4;
        let fd = (energy(&plus) - energy(&minus)) / 2e-4;
        assert!((actual[rows.post_gradient + 3] - fd).abs() < 2e-6, "ACP FD");
    }
}
