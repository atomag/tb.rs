//! Reverse the image-local anisotropy field using device integral adjoints.
use super::*;
use crate::xtb::h0::{
    gxtb_h0_binary_anisotropy_pair_scale, gxtb_h0_binary_anisotropy_reference_distance,
    GXTB_H0_BINARY_ANISOTROPY_CUTOFF, GXTB_H0_BINARY_ANISOTROPY_STEEPNESS,
};

pub(super) fn append(
    build: &mut Recorder<'_>,
    structure: &Structure,
    positions: &wgpu::Buffer,
    cell: [[f32; 4]; 3],
    rows: Rows,
    output: &wgpu::Buffer,
) -> Result<()> {
    let nat = structure.natoms;
    let params = build.uniform(
        "anisotropy response adjoint parameters",
        &[
            [u32n(nat)?, u32n(rows.len)?, 0, 0],
            [0, 0, 0, u32n(rows.anisotropy_adjoint)?],
        ],
    );
    let atoms = build.output::<GeometryAtom>("anisotropy response adjoints", nat)?;
    let status = build.status.clone();
    build.invocations(
        "gxtb_response_anisotropy_pack_main",
        &[
            (0, &params),
            (1, output),
            (2, positions),
            (3, &atoms),
            (4, &status),
        ],
        nat,
    )?;
    let images = crate::periodic_pair::lattice_images_for_structure_cutoff(
        structure,
        GXTB_H0_BINARY_ANISOTROPY_CUTOFF,
    )?;
    let mut tasks = Vec::new();
    for i in 0..nat {
        for j in 0..i {
            let zi = usize::from(structure.elements[i].atomic_number());
            let zj = usize::from(structure.elements[j].atomic_number());
            let scale = gxtb_h0_binary_anisotropy_pair_scale(zi, zj)?;
            let reference = gxtb_h0_binary_anisotropy_reference_distance(zi, zj)?;
            for image in &images {
                let image = [image[0], image[1], image[2], 0];
                if !within(structure, i, j, image, GXTB_H0_BINARY_ANISOTROPY_CUTOFF) {
                    continue;
                }
                tasks.push(GeometryTask {
                    atoms: [u32n(i)?, u32n(j)?, 0, 2],
                    image_j: image,
                    image_k: [0; 4],
                    p: [
                        [
                            scale as f32,
                            reference as f32,
                            GXTB_H0_BINARY_ANISOTROPY_STEEPNESS as f32,
                            0.0,
                        ],
                        [0.0; 4],
                        [0.0; 4],
                        [GXTB_H0_BINARY_ANISOTROPY_CUTOFF as f32, 0.0, 0.0, 0.0],
                    ],
                });
            }
        }
    }
    const ANISOTROPY_RECORD_BATCH: usize = 4096;
    let input = build.storage("anisotropy response integer image tasks", &tasks)?;
    let records = build.output::<[f32; 32]>(
        "anisotropy response bounded records",
        ANISOTROPY_RECORD_BATCH,
    )?;
    for first in (0..tasks.len()).step_by(ANISOTROPY_RECORD_BATCH) {
        let count = (tasks.len() - first).min(ANISOTROPY_RECORD_BATCH);
        let params = build.uniform(
            "anisotropy response geometry window",
            &GeometryParams {
                counts: [u32n(count)?, u32n(nat)?, u32n(first)?, 0],
                cell,
            },
        );
        build.invocations(
            "gxtb_response_h0_anisotropy_main",
            &[
                (0, &params),
                (1, &atoms),
                (2, &input),
                (3, &records),
                (4, &status),
            ],
            count,
        )?;
        let mut routes = vec![Vec::new(); rows.len];
        for (record, t) in tasks[first..first + count].iter().enumerate() {
            route_pair(&mut routes, rows, t.atoms, record * 32, false, false);
        }
        build.gather(&routes, product(count, 32)?, &records, output, true)?;
    }
    Ok(())
}
