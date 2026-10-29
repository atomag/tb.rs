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
    sources: Sources,
    input: &wgpu::Buffer,
    rows: Rows,
    output: &wgpu::Buffer,
    cell: [[f32; 4]; 3],
) -> Result<()> {
    let basis = &prepared.acp_basis;
    let (atoms, shell_inputs, projectors) =
        crate::scf::f32_native::gxtb_acp_prepared_inputs_f32(structure, &prepared.state, basis)?;
    let positions = structure
        .positions
        .iter()
        .map(|p| [p.x as f32, p.y as f32, p.z as f32])
        .collect::<Vec<_>>();
    let model = crate::xtb::acp::AcpModel::new(crate::xtb::acp::AcpParameters::from_gxtb_tables())?;
    let images = model.periodic_projector_images(structure, basis)?;
    let image_f32 = images
        .iter()
        .map(|r| r.map(|x| x as f32))
        .collect::<Vec<_>>();
    let resident = build.context.gxtb_acp_from_qvszp_images_buffer_f32(
        &atoms,
        &positions,
        &shell_inputs,
        &projectors,
        basis.intcut as f32,
        &image_f32,
    )?;
    let mut shells = Vec::<[u32; 4]>::new();
    let mut owners = Vec::<[u32; 4]>::new();
    let mut primitive = 0;
    for (s, shell) in shell_inputs.iter().enumerate() {
        shells.push([
            shell.atom,
            u32n(primitive)?,
            u32n(shell.primitives.len())?,
            shell.angular,
        ]);
        owners.push([
            shell.atom,
            u32n(basis.iao_sh[s])?,
            u32n(basis.nao_sh[s])?,
            0,
        ]);
        primitive += shell.primitives.len();
    }
    let mut aux = 0;
    for p in &projectors {
        shells.push([p.atom, u32n(primitive)?, 1, p.angular]);
        primitive += 1;
        owners.push([p.atom, u32n(aux)?, 2 * p.angular + 1, 0]);
        aux += (2 * p.angular + 1) as usize;
    }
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
    let shell_buffer = build.storage("ACP derivative shells", &shells)?;
    let owner_buffer = build.storage("ACP derivative AO owners", &owners)?;
    let maximum = shells.iter().map(|s| s[3] as usize).max().unwrap_or(0);
    if maximum > 3 {
        return Err(Error::InvalidInput(
            "GPU ACP response supports s/p/d/f shells".into(),
        ));
    }
    let cart_stride = 19 * ((maximum + 1) * (maximum + 2) / 2).pow(2);
    let sph_stride = 19 * (2 * maximum + 1).pow(2);
    let capacity = 32;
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
    let mut batch = Vec::with_capacity(capacity);
    let flush = |batch: &mut Vec<Pair>, build: &mut Recorder<'_>| -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        let pairs = build.storage("ACP derivative pair tile", batch)?;
        let ip = build.uniform(
            "ACP integral parameters",
            &IntegralParams {
                counts: [
                    u32n(batch.len())?,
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
            batch.len(),
        )?;
        build.workgroups(
            "gxtb_response_integral_spherical_main",
            &bindings,
            batch.len(),
        )?;
        let cp = build.uniform(
            "ACP contraction parameters",
            &Params {
                counts: [u32n(n)?, u32n(naux)?, u32n(batch.len())?, u32n(sph_stride)?],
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
            batch.len(),
        )?;
        let mut routes = vec![Vec::new(); rows.len];
        for (k, p) in batch.iter().enumerate() {
            let i = owners[p.info[0] as usize][0] as usize;
            let j = owners[p.info[1] as usize][0] as usize;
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
        build.gather(&routes, batch.len() * 32, &records, output, true)?;
        batch.clear();
        Ok(())
    };
    for (p, projector) in projectors.iter().enumerate() {
        for (s, shell) in shell_inputs.iter().enumerate() {
            let min_alpha = shell
                .primitives
                .iter()
                .map(|p| p.exponent as f64)
                .fold(f64::INFINITY, f64::min);
            let beta = projector.exponent as f64;
            let reduced = min_alpha * beta / (min_alpha + beta);
            for &r in &images {
                let displacement = structure.positions[projector.atom as usize]
                    - structure.positions[shell.atom as usize]
                    + Vector3::from(r);
                // Conservative topology only: the device recurrence applies
                // the exact primitive cutoff after f32 input lowering.
                if reduced * displacement.norm_squared() > basis.intcut * (1.0 + 1e-5) {
                    continue;
                }
                let mut image = integer_image(&inverse, r)?;
                for a in 0..3 {
                    image[a] = -image[a];
                }
                batch.push(Pair {
                    info: [u32n(s)?, u32n(shell_inputs.len() + p)?, 0, 0],
                    image_scale: image,
                });
                if batch.len() == capacity {
                    flush(&mut batch, build)?;
                }
            }
        }
    }
    flush(&mut batch, build)?;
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
        append(
            &mut build, &s, &prepared, sources, &input, rows, &output, cell,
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
