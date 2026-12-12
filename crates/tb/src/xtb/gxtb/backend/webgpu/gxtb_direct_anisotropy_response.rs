//! Reverse the image-local anisotropy field using device integral adjoints.
use super::*;

pub(super) fn append(
    build: &mut Recorder<'_>,
    geometry: &super::super::gxtb_periodic::PeriodicResponseGeometry,
    rows: Rows,
    output: &wgpu::Buffer,
) -> Result<()> {
    let [params, species, pairs, shifts] = &geometry.field_tables;
    let layout = build.uniform(
        "periodic H1 gradient offset",
        &[u32n(rows.anisotropy_adjoint)?, u32::from(geometry.finite_ranges.is_some()), 0, 0],
    );
    let records = build.output::<[f32; 16]>("periodic H1 gradient and strain", rows.nat)?;
    let status = build.status.clone();
    build.workgroups(
        "gxtb_periodic_h1_field_gradient_main",
        &[
            (0, params),
            (1, species),
            (3, pairs),
            (4, shifts),
            (5, &geometry.data),
            (6, output),
            (7, &records),
            (8, &layout),
            (9, &status),
        ],
        rows.nat,
    )?;
    gather_atom_response(build, rows, &records, output)
}
