//! Molecular shell, multipole and repulsion derivatives at fixed accepted populations.
use super::*;

pub(super) fn append(
    build: &mut Recorder<'_>,
    model: &Model,
    prepared: &PreparedSystem,
    structure: &Structure,
    geometry: &super::super::gxtb_periodic::PeriodicResponseGeometry,
    sources: Sources,
    input: &wgpu::Buffer,
    rows: Rows,
    output: &wgpu::Buffer,
) -> Result<wgpu::Buffer> {
    let n = structure.natoms;
    let basis = &prepared.acp_basis;
    if structure.periodic != mctc::io::PeriodicBoundary::None
        || n == 0 || n != rows.nat || n != sources.nat || n != model.atomic_numbers().len()
        || sources.nao != basis.nao() || sources.nsh != basis.nsh
        || geometry.finite_ranges.is_none() || geometry.descriptor_images.count != 1
        || input.size() < product(sources.len, 8)? as u64
        || output.size() < product(rows.len, 8)? as u64
    {
        return Err(Error::InvalidInput("inconsistent molecular response layout".into()));
    }

    let context = build.context;
    let retained = context.gxtb_potential.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let potential = retained.as_ref().ok_or_else(|| {
        Error::InvalidInput("molecular response requires the accepted potential".into())
    })?;
    let plan = potential.finite_plan.as_ref().filter(|plan| {
        std::ptr::eq(plan.geometry.as_ptr(), geometry)
            && potential.shell_count == sources.nsh && potential.atom_count == n
            && sources.nspin == 1 + usize::from(potential.has_spin)
    }).ok_or_else(|| Error::InvalidInput("molecular response lost its forward operators".into()))?;

    // Each pair stores the TB/AES gradient, the repulsion radial slope and four CN adjoints.
    // Each atom also has one onsite CN adjoint. No pair directory is needed.
    let pairs = product(n, n - 1)? / 2;
    let words = product(8, pairs)?.checked_add(n)
        .ok_or_else(|| Error::InvalidInput("molecular response extent overflow".into()))?;
    u32n(words)?;
    let records = build.output::<f32>("molecular potential pair derivatives", words)?;
    let offsets = build.uniform("molecular potential response offsets", &[
        [u32n(sources.shell_charge)?, u32n(sources.switched_shell_charge)?,
         u32n(sources.atom_charge)?, u32n(sources.repulsion_scale)?],
        [u32n(sources.dipole)?, u32n(sources.quadrupole)?, u32n(rows.post_sigma)?, 0],
        [u32n(rows.pre_gradient)?, u32n(rows.post_gradient)?, u32n(rows.pre_cn)?, u32n(rows.post_cn)?],
    ]);
    let status = build.status.clone();
    let [rep, _, species, pairs_table] = &geometry.repulsion_tables;
    build.invocations("gxtb_finite_potential_response_main", &[
        (0, &plan.params), (1, &geometry.data), (2, &plan.laws),
        (4, &potential.fused_shell_static), (6, &potential.dipole_response),
        (7, &potential.reference_distances), (8, &status), (10, &offsets),
        (11, rep), (12, species), (13, pairs_table), (14, input), (15, &records),
    ], pairs + n)?;
    build.workgroups("gxtb_finite_potential_gather_main", &[
        (0, &plan.params), (1, &geometry.data), (8, &status), (10, &offsets),
        (15, &records), (16, output),
    ], n + 1)?;
    // The molecular CN reverse pass reads the original split coordinates.
    Ok(geometry.data.clone())
}
