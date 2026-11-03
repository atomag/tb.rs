//! Fixed-radius SI149 exchange response; electronic and radial derivatives stay on device.
use super::*;
use crate::basis::BasisSet;
use crate::xtb::gxtb::exchange::{mulliken, periodic};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GammaTask {
    atoms: [u32; 4],
    ranges: [u32; 4],
    image: [i32; 4],
    beta: [f32; 2],
    hardness: [f32; 2],
}
fn split(value: f64) -> Result<[f32; 2]> {
    let high = value as f32;
    let low = (value - f64::from(high)) as f32;
    if !high.is_finite() || !low.is_finite() {
        return Err(Error::InvalidInput(
            "Gamma response input exceeds finite device range".into(),
        ));
    }
    Ok([high, low])
}

pub(super) fn append(
    build: &mut Recorder<'_>,
    structure: &Structure,
    basis: &BasisSet,
    radii: gxtb::GammaExchangeTruncation,
    adjoint: &wgpu::Buffer,
    rows: Rows,
    output: &wgpu::Buffer,
) -> Result<()> {
    let pairs = periodic::truncated::supported_pairs(structure, radii)?;
    let k = mulliken::Kernel::gxtb_2025_defaults();
    if k.radial_power != 1.0 {
        return Err(Error::InvalidInput(
            "resident Gamma response requires radial power one".into(),
        ));
    }
    let refs = mulliken::gxtb_mfx_reference_distances_from_tables(structure)?;
    let mut ranges = vec![[u32::MAX, 0]; basis.nsh];
    for (ao, &sh) in basis.ao2sh.iter().enumerate() {
        ranges[sh][0] = ranges[sh][0].min(u32n(ao)?);
        ranges[sh][1] = u32n(ao + 1)?;
    }
    let mut tasks = Vec::new();
    for ([i, j], image) in pairs {
        for ish in basis.ish_at[i]..basis.ish_at[i] + basis.nsh_at[i] {
            for jsh in basis.ish_at[j]..basis.ish_at[j] + basis.nsh_at[j] {
                tasks.push(GammaTask {
                    atoms: [u32n(i)?, u32n(j)?, 0, 0],
                    ranges: [
                        ranges[ish][0],
                        ranges[ish][1],
                        ranges[jsh][0],
                        ranges[jsh][1],
                    ],
                    image: [image[0], image[1], image[2], 0],
                    beta: split(
                        k.screening_intercept + k.screening_reference_distance_slope * refs[[i, j]],
                    )?,
                    hardness: split(periodic::pair_hardness(structure, basis, ish, jsh, false)?)?,
                });
            }
        }
    }
    if tasks.is_empty() {
        return Ok(());
    }
    let mut geometry = Vec::with_capacity(3 * structure.natoms + 14);
    for point in &structure.positions {
        for &x in point.iter() {
            geometry.push(split(x)?);
        }
    }
    for &x in structure
        .lattice
        .as_ref()
        .expect("validated Gamma cell")
        .vectors
        .iter()
    {
        geometry.push(split(x)?);
    }
    let (rd, rc) = radii.radii();
    for x in [
        rd,
        rc,
        k.fock_exchange_fraction,
        k.range_separation,
        2.0 / std::f64::consts::PI.sqrt(),
    ] {
        geometry.push(split(x)?);
    }
    let shape = build.uniform(
        "Gamma radial response shape",
        &[
            u32n(tasks.len())?,
            u32n(basis.nao)?,
            u32n(structure.natoms)?,
            0,
        ],
    );
    let geometry = build.storage("Gamma radial raw geometry and parameters", &geometry)?;
    let task_buffer = build.storage("Gamma radial shell-pair topology", &tasks)?;
    let records =
        build.output::<[f32; 2]>("Gamma radial derivative records", product(tasks.len(), 15)?)?;
    let status = build.status.clone();
    build.invocations(
        "gxtb_gamma_radial_main",
        &[
            (0, &shape),
            (1, &geometry),
            (2, &task_buffer),
            (3, adjoint),
            (4, &records),
            (5, &status),
        ],
        tasks.len(),
    )?;
    let mut routes = vec![Vec::new(); rows.len];
    for (index, task) in tasks.iter().enumerate() {
        let mut add = |target: usize, component: usize| -> Result<()> {
            let source = 2 * (15 * index + component);
            routes[target].extend([u32n(source)?, u32n(source + 1)?]);
            Ok(())
        };
        for a in 0..3 {
            add(rows.post_gradient + 3 * task.atoms[0] as usize + a, a)?;
            add(rows.post_gradient + 3 * task.atoms[1] as usize + a, 3 + a)?;
            for b in 0..3 {
                add(rows.post_sigma + 3 * a + b, 6 + 3 * a + b)?;
            }
        }
    }
    build.gather(&routes, product(tasks.len(), 30)?, &records, output, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::Point3;
    use ndarray::Array2;

    #[test]
    fn webgpu_gamma_radial_response() {
        let context = WebGpuContext::request_blocking().expect("hardware WebGPU required");
        let base = Structure::new(
            vec![Element::Carbon, Element::Oxygen],
            vec![Point3::origin(), Point3::new(1.7, 0.4, 0.2)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(8.0, 1.3, 0.2, 0.0, 9.0, 0.7, 0.0, 0.0, 10.0)),
            PeriodicBoundary::Bulk,
        );
        let radii = gxtb::GammaExchangeTruncation::new(2.0, 3.0).unwrap();
        let mut model = Model::from_gxtb_tables(&base).unwrap();
        model.set_gamma_exchange_truncation(Some(radii));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&base, 0.0)
            .unwrap();
        let basis = &prepared.acp_basis;
        let rows = Rows::new(base.natoms).unwrap();
        let a = Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
            0.03 * ((3 * i + 7 * j + 1) as f64).sin()
        });
        let data = a
            .iter()
            .map(|&v| split(v))
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let input = context
            .create_storage("Gamma derivative test adjoint", &data)
            .unwrap();
        let mut maximum = 0.0_f64;
        let mut nonzero = false;
        for r in [1.4, 2.0, 2.000001, 2.5, 2.999999, 3.0, 3.2] {
            for wrapped in [false, true] {
                let mut s = base.clone();
                s.positions[1] = Point3::new(0.8 * r, 0.6 * r, 0.0);
                if wrapped {
                    s.positions[1] += s.lattice.as_ref().unwrap().vectors.column(1);
                }
                let (_, gradient, sigma) =
                    periodic::truncated::mfx(&s, basis, radii, Some(a.view())).unwrap();
                nonzero |= gradient.iter().any(|v| v.abs() > 1e-4);
                let output = context
                    .create_output::<[f32; 2]>("Gamma derivative test output", rows.len)
                    .unwrap();
                let mut build = Recorder::new(&context).unwrap();
                append(&mut build, &s, basis, radii, &input, rows, &output).unwrap();
                let graph = build.finish();
                let encoder = context.device.create_command_encoder(&Default::default());
                let encoder = graph.encode(&context, encoder);
                let actual = context
                    .begin_readback_many(
                        encoder,
                        &[(&output, rows.len * 8), (&graph.status, 4)],
                        "Gamma radial test readback",
                    )
                    .unwrap()
                    .wait_decode(|data| {
                        assert_eq!(
                            pod_slice_from_bytes::<u32>(data[1], 1, "Gamma status")?[0],
                            0
                        );
                        Ok(
                            pod_slice_from_bytes::<[f32; 2]>(data[0], rows.len, "Gamma response")?
                                .iter()
                                .map(|v| f64::from(v[0]) + f64::from(v[1]))
                                .collect::<Vec<_>>(),
                        )
                    })
                    .unwrap();
                for axis in 0..3 {
                    for atom in 0..2 {
                        maximum = maximum.max(
                            (actual[rows.post_gradient + 3 * atom + axis] - gradient[[atom, axis]])
                                .abs(),
                        );
                    }
                }
                for i in 0..9 {
                    maximum =
                        maximum.max((actual[rows.post_sigma + i] - sigma[[i / 3, i % 3]]).abs());
                }
                assert!(maximum < 2e-10, "r={r} wrapped={wrapped} error={maximum:e}");
            }
        }
        assert!(
            nonzero,
            "radial-force comparison must exercise a nonzero derivative"
        );
        eprintln!("GAMMA_RADIAL cpu_gpu_error={maximum:e}");
    }
}
